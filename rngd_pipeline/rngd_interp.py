"""
rngd_interp.py — NPU 특화 IR 참조 해석기 (v0.9.0, 2차 자체 점검 F-15 조치)

변환이 끝난 NPU 특화 IR(rngd.* 연산과 남은 표준 연산)을 IR_SPEC.md의 정의대로 numpy로 실행한다.
그 결과를 표준 IR(linalg)의 실행 결과(RefBackend)와 비교하면, 변환 규칙이 연산을 잘못 대응시키거나
(M-01: 덧셈→뺄셈) 속성을 빠뜨린 경우(M-03: transpose_rhs 누락)를 숫자로 찾을 수 있다(Level 2.5).

원칙
  명세대로     rngd.* 연산은 IR_SPEC.md 4절의 의미로만 실행한다. 변환 전 IR을 참고해 고치지 않는다.
  실패 기본값  해석할 수 없는 연산·속성, shape 불일치, 초기화되지 않은 텐서(tensor.empty)를 값으로 읽는 경우는
               모두 오류다. 오류는 「통과」가 아니라 「실패」로 보고된다.
  f64 계산     입력·가중치(f32)를 f64로 올려 계산한다. 비교 대상(linalg 실행)과의 차이는 f32 반올림 수준이다.

사용
  outs, info = interpret(module, [x_numpy])
  r = compare(outs[0], reference)       # {"passed", "rel", "max_diff", "ref_max", "reason"}
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

REL_TOL = 1e-4       # linalg RefBackend 비교(verify_transform)와 같은 기준: 상대 0.01%
DTYPE = np.float64


class InterpError(Exception):
    """해석할 수 없는 IR. 메시지는 사용자에게 그대로 보인다."""


@dataclass
class InterpInfo:
    ops_evaluated: dict = field(default_factory=dict)     # 연산 이름 → 실행 횟수
    uninit_reads: list = field(default_factory=list)      # 초기화되지 않은 텐서를 값으로 읽은 연산


class _Uninit(np.ndarray):
    """tensor.empty 결과. 값으로 읽으면 오류 (모양 변환·전치 등 데이터 이동은 그대로 전달)."""


class _Bad:
    """해석하지 못한 결과. 쓰이지 않으면 문제없고, 값으로 읽으면 그때 오류가 된다."""
    def __init__(self, msg: str):
        self.msg = msg


def _uninit(shape) -> np.ndarray:
    return np.full(shape, np.nan, dtype=DTYPE).view(_Uninit)


# ── 타입·속성 읽기 ─────────────────────────────────────────────────

def _n(o) -> str:
    """연산 이름 (func.func의 OpView .name은 함수 이름이라 operation.name을 쓴다)"""
    return o.operation.name


def _shape(t) -> list[int]:
    s = str(t)
    m = re.match(r"tensor<(.*)>", s)
    if not m:
        return []
    dims = m.group(1).split("x")[:-1]
    if any(not d.isdigit() for d in dims):
        raise InterpError(f"정적 shape이 아닌 텐서: {s}")
    return [int(d) for d in dims]


def _attr(op, name):
    try:
        return op.attributes[name]
    except (KeyError, IndexError):
        return None


def _str_attr(op, name) -> str | None:
    a = _attr(op, name)
    if a is None:
        return None
    s = str(a)
    return s[1:-1] if s.startswith('"') and s.endswith('"') else s


def _int_list_attr(op, name) -> list[int]:
    s = _str_attr(op, name)
    if s is None:
        raise InterpError(f"{_n(op)}: 속성 {name} 없음")
    return [int(v) for v in re.findall(r"-?\d+", s.split(":")[-1] if s.startswith("array") else s)]


def _const_value(op):
    from torch_mlir.ir import DenseElementsAttr, FloatAttr, IntegerAttr
    a = _attr(op, "value")
    try:
        d = DenseElementsAttr(a)
        arr = np.asarray(d)            # MLIR 저장소를 복사하지 않고 읽음 (실규모 가중치 메모리 절약)
        shape = _shape(op.results[0].type)
        arr = np.broadcast_to(arr, shape) if arr.shape != tuple(shape) else arr
        # 가중치는 원래 정밀도(f32)로 둔다: 연산할 때 f64로 올라가며, 실규모에서도 메모리를 두 배로 쓰지 않음
        return arr if arr.dtype.kind == "f" else arr.astype(np.int64)
    except (ValueError, TypeError):
        pass
    for cls in (FloatAttr, IntegerAttr):
        try:
            return float(cls(a).value) if cls is FloatAttr else int(cls(a).value)
        except (ValueError, TypeError):
            continue
    raise InterpError(f"arith.constant 값을 읽을 수 없음: {str(a)[:60]}")


def _parse_map(s: str):
    m = re.search(r"\(([^)]*)\)\s*->\s*\(([^)]*)\)", s)
    if not m:
        raise InterpError(f"indexing map을 읽을 수 없음: {s}")
    dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
    res = []
    for r in (x.strip() for x in m.group(2).split(",") if x.strip()):
        if r in dims:
            res.append(dims.index(r))
        elif r == "0":
            res.append(None)          # 상수 0 축 (크기 1)
        else:
            raise InterpError(f"지원하지 않는 indexing map 식: {r}")
    return len(dims), res


# ── 수식 연산 (본문·rngd.elementwise 공통) ───────────────────────────

_CHUNK = 1 << 22      # f32 가중치를 f64로 올릴 때 한 번에 올리는 원소 수 (약 32 MB)


def _mm(a, b):
    """행렬 곱 (f64). 큰 f32 가중치는 열 단위로 나눠 올려 실규모에서도 사본을 만들지 않는다."""
    a = np.asarray(a, dtype=DTYPE)
    if b.dtype == DTYPE or b.shape[-1] * b.shape[-2] <= _CHUNK:
        return np.matmul(a, np.asarray(b, dtype=DTYPE))
    step = max(1, _CHUNK // b.shape[-2])
    parts = [np.matmul(a, np.asarray(b[..., j:j + step], dtype=DTYPE)) for j in range(0, b.shape[-1], step)]
    return np.concatenate(parts, axis=-1)


def _erf(x):
    v = np.vectorize(math.erf, otypes=[DTYPE])
    return v(x)


UNARY = {
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "erf": _erf, "negf": np.negative,
    "pow2": np.square, "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "relu": lambda x: np.maximum(x, 0.0),
    "gelu": lambda x: x * 0.5 * (1.0 + _erf(x / math.sqrt(2.0))),
    "silu": lambda x: x / (1.0 + np.exp(-x)),
}
BINARY = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}

_BODY_BINARY = {"arith.addf": np.add, "arith.subf": np.subtract, "arith.mulf": np.multiply,
                "arith.divf": np.divide, "arith.maximumf": np.maximum, "arith.maxf": np.maximum,
                "arith.minimumf": np.minimum, "arith.minf": np.minimum, "math.powf": np.power,
                "arith.addi": np.add, "arith.subi": np.subtract, "arith.muli": np.multiply}
_BODY_UNARY = {"math.exp": np.exp, "math.log": np.log, "math.sqrt": np.sqrt,
               "math.rsqrt": lambda x: 1.0 / np.sqrt(x), "math.tanh": np.tanh, "math.sin": np.sin,
               "math.cos": np.cos, "math.erf": _erf, "arith.negf": np.negative, "math.absf": np.abs}
_CMPF = {"oeq": np.equal, "ueq": np.equal, "one": np.not_equal, "une": np.not_equal,
         "ogt": np.greater, "ugt": np.greater, "oge": np.greater_equal, "uge": np.greater_equal,
         "olt": np.less, "ult": np.less, "ole": np.less_equal, "ule": np.less_equal}
_CMPF_NUM = {1: "oeq", 2: "ogt", 3: "oge", 4: "olt", 5: "ole", 6: "one",
             8: "ueq", 9: "ugt", 10: "uge", 11: "ult", 12: "ule", 13: "une"}
_COMBINERS = {"arith.addf": (np.add, np.sum), "arith.maximumf": (np.maximum, np.max),
              "arith.maxf": (np.maximum, np.max), "arith.minimumf": (np.minimum, np.min),
              "arith.minf": (np.minimum, np.min), "arith.mulf": (np.multiply, np.prod),
              "arith.addi": (np.add, np.sum)}


def _predicate(op) -> str:
    s = _str_attr(op, "predicate") or ""
    m = re.search(r"(\d+)", s)
    if m and s.strip().split(":")[0].strip().isdigit():
        return _CMPF_NUM.get(int(m.group(1)), "?")
    for k in _CMPF:
        if k in s:
            return k
    return _CMPF_NUM.get(int(m.group(1)), "?") if m else "?"


# ── 해석기 ──────────────────────────────────────────────────────────

class _Interp:
    def __init__(self, func, inputs):
        self.env = {}
        self.info = InterpInfo()
        block = func.regions[0].blocks[0]
        args = list(block.arguments)
        if len(args) != len(inputs):
            raise InterpError(f"입력 개수 불일치: IR {len(args)}개, 주어진 입력 {len(inputs)}개")
        for a, x in zip(args, inputs):
            x = np.asarray(x, dtype=DTYPE)
            if list(x.shape) != _shape(a.type):
                raise InterpError(f"입력 shape 불일치: IR {_shape(a.type)}, 입력 {list(x.shape)}")
            self.env[a] = x
        self.ret = None
        for op in block.operations:
            if _n(op) == "func.return":
                self.ret = op
        if self.ret is None:
            raise InterpError("func.return 없음")

    def value(self, v):
        if v not in self.env:
            self._compute(v)
        x = self.env[v]
        if isinstance(x, _Bad):
            raise InterpError(x.msg)
        return x

    def _compute(self, v):
        owner = v.owner
        if not hasattr(owner, "operation"):
            raise InterpError("함수 인자가 아닌 블록 인자를 함수 본문에서 읽음")
        outs = self.eval_op(owner)
        for r, val in zip(owner.results, outs):
            self.env[r] = val

    def read(self, op, idx):
        """연산의 피연산자를 값으로 읽는다. 초기화되지 않은 텐서면 기록하고 오류."""
        x = self.value(op.operands[idx])
        if isinstance(x, _Uninit):
            label = f"{_n(op)}" + (f"({_str_attr(op, 'op')})" if _attr(op, "op") is not None else "")
            self.info.uninit_reads.append(f"{label}의 {idx + 1}번째 피연산자")
            raise InterpError(f"{label}의 {idx + 1}번째 피연산자가 초기화되지 않은 텐서(tensor.empty)입니다. "
                              "변환에서 값(상수 등)이 빠졌을 수 있습니다")
        return x

    def check_shape(self, op, arr, idx=0):
        want = _shape(op.results[idx].type)
        if list(np.shape(arr)) != want:
            label = _n(op) + (f"({_str_attr(op, 'op')})" if _attr(op, "op") is not None else "")
            raise InterpError(f"{label}: 계산 결과 shape {list(np.shape(arr))} ≠ IR 결과 타입 {want}")
        return arr

    def eval_op(self, op):
        name = _n(op)
        self.info.ops_evaluated[name] = self.info.ops_evaluated.get(name, 0) + 1
        h = getattr(self, "op_" + name.replace(".", "_"), None)
        if h is None:
            raise InterpError(f"해석할 수 없는 연산: {name}")
        out = h(op)
        return out if isinstance(out, list) else [out]

    # 표준 연산 ──────────────────────────────────────────────
    def op_arith_constant(self, op):
        return _const_value(op)

    def op_tensor_empty(self, op):
        return _uninit(_shape(op.results[0].type))

    def _reshape(self, op):
        x = self.value(op.operands[0])
        want = _shape(op.results[0].type)
        if int(np.prod(np.shape(x))) != int(np.prod(want)):
            raise InterpError(f"{_n(op)}: 원소 수가 다름 {list(np.shape(x))} → {want}")
        y = np.reshape(np.asarray(x), want)
        return y.view(_Uninit) if isinstance(x, _Uninit) else y

    op_tensor_expand_shape = _reshape
    op_tensor_collapse_shape = _reshape
    op_tensor_reshape = _reshape

    def op_tensor_cast(self, op):
        return self.check_shape(op, self.value(op.operands[0]))

    def op_tensor_extract_slice(self, op):
        if len(op.operands) != 1:
            raise InterpError("tensor.extract_slice: 동적 위치는 지원하지 않음")
        x = self.read(op, 0)
        off, size, stride = (_int_list_attr(op, k) for k in ("static_offsets", "static_sizes", "static_strides"))
        sl = tuple(slice(o, o + s * st, st) for o, s, st in zip(off, size, stride))
        return self.check_shape(op, np.reshape(x[sl], _shape(op.results[0].type)))

    def op_tensor_insert_slice(self, op):
        if len(op.operands) != 2:
            raise InterpError("tensor.insert_slice: 동적 위치는 지원하지 않음")
        src, dst = self.read(op, 0), np.array(self.value(op.operands[1]), dtype=DTYPE)
        off, size, stride = (_int_list_attr(op, k) for k in ("static_offsets", "static_sizes", "static_strides"))
        sl = tuple(slice(o, o + s * st, st) for o, s, st in zip(off, size, stride))
        dst[sl] = np.reshape(src, dst[sl].shape)
        return dst

    def op_tensor_concat(self, op):
        dim = int(re.findall(r"-?\d+", _str_attr(op, "dim"))[0])
        parts = [self.read(op, i) for i in range(len(op.operands))]
        return self.check_shape(op, np.concatenate(parts, axis=dim))

    def op_linalg_fill(self, op):
        v = self.read(op, 0)
        return np.full(_shape(op.results[0].type), v, dtype=DTYPE)

    def _matmul(self, op, batch):
        a, b, c = self.read(op, 0), self.read(op, 1), self.read(op, 2)
        return self.check_shape(op, c + _mm(a, b))

    def op_linalg_matmul(self, op):
        return self._matmul(op, False)

    def op_linalg_batch_matmul(self, op):
        return self._matmul(op, True)

    def op_linalg_matvec(self, op):
        a, b, c = self.read(op, 0), self.read(op, 1), self.read(op, 2)
        return self.check_shape(op, c + a @ b)

    def op_linalg_dot(self, op):
        a, b, c = self.read(op, 0), self.read(op, 1), self.read(op, 2)
        return self.check_shape(op, c + np.dot(a, b))

    def op_linalg_transpose(self, op):
        return self.check_shape(op, np.transpose(self.read(op, 0), _int_list_attr(op, "permutation")))

    def op_linalg_generic(self, op):
        n_res = len(op.results)
        n_ins = len(op.operands) - n_res
        n_loops = _parse_map(str(list(op.attributes["indexing_maps"])[0]))[0]
        maps = [_parse_map(str(m))[1] for m in op.attributes["indexing_maps"]]
        iters = [("reduction" in str(t)) for t in op.attributes["iterator_types"]]
        # 반복 공간 크기
        bounds = [None] * n_loops
        for i, m in enumerate(maps):
            shp = _shape(op.operands[i].type)
            for ax, d in enumerate(m):
                if d is not None:
                    if bounds[d] not in (None, shp[ax]):
                        raise InterpError("linalg.generic: 반복 축 크기가 피연산자마다 다름")
                    bounds[d] = shp[ax]
        if any(b is None for b in bounds):
            raise InterpError("linalg.generic: 크기를 알 수 없는 반복 축")

        def lift(arr, m):
            """피연산자 배열을 반복 공간(n_loops축)으로 올린다 (방송 가능한 모양)."""
            arr = np.asarray(arr)[tuple(0 if d is None else slice(None) for d in m)]
            dims = [d for d in m if d is not None]
            order = sorted(range(len(dims)), key=lambda k: dims[k])
            arr = np.transpose(arr, order)
            shape = [1] * n_loops
            for pos, k in enumerate(order):
                shape[dims[k]] = arr.shape[pos]
            return np.reshape(arr, shape)

        block = op.regions[0].blocks[0]
        bargs = list(block.arguments)
        benv = {}
        for i in range(n_ins):
            benv[bargs[i]] = lift(self.read(op, i), maps[i])
        out_args = bargs[n_ins:]
        inits = [self.value(op.operands[n_ins + j]) for j in range(n_res)]

        yield_op = list(block.operations)[-1]

        def in_body(owner):
            return hasattr(owner, "operation") and owner.operation.parent == op.operation

        def depends_on_out(v):
            if v in out_args:
                return True
            owner = v.owner
            return in_body(owner) and any(depends_on_out(x) for x in owner.operands)

        def bval(v):
            if v in benv:
                return benv[v]
            if v in out_args:
                raise InterpError("linalg.generic: 출력 누적값을 축소 결합 밖에서 읽음")
            owner = v.owner
            if in_body(owner):
                benv[v] = self._body_op(owner, bval)
                return benv[v]
            x = self.value(v)               # 본문 밖에서 정의된 값 (상수 등)
            if isinstance(x, _Uninit):
                raise InterpError("linalg.generic 본문이 초기화되지 않은 텐서를 읽음")
            return x

        loop_shape = tuple(bounds)
        red_axes = tuple(k for k, r in enumerate(iters) if r)
        results = []
        for j, yv in enumerate(yield_op.operands):
            try:
                results.append(self._generic_result(op, j, yv, maps[n_ins + j], n_loops, bounds, loop_shape,
                                                    red_axes, out_args, inits, lift, bval, depends_on_out, in_body))
            except InterpError as e:
                results.append(_Bad(str(e)))
        return results

    def _generic_result(self, op, j, yv, out_map, n_loops, bounds, loop_shape, red_axes, out_args, inits,
                        lift, bval, depends_on_out, in_body):
        if not red_axes:
            if yv == out_args[j]:
                full = lift(inits[j], out_map)
            else:
                if depends_on_out(yv):
                    raise InterpError("linalg.generic: 병렬 반복에서 출력 초기값을 계산에 사용 (지원하지 않음)")
                full = bval(yv)
            full = np.broadcast_to(full, loop_shape)
        else:
            comb = yv.owner
            if not in_body(comb) or _n(comb) not in _COMBINERS:
                raise InterpError("linalg.generic: 축소 결합 형태를 해석할 수 없음")
            a0, a1 = comb.operands[0], comb.operands[1]
            if a1 == out_args[j]:
                expr = a0
            elif a0 == out_args[j]:
                expr = a1
            else:
                raise InterpError("linalg.generic: 축소 결합에 출력 누적값이 없음")
            if depends_on_out(expr):
                raise InterpError("linalg.generic: 축소 식이 출력 누적값에 의존함")
            pair, reducer = _COMBINERS[_n(comb)]
            vals = np.broadcast_to(bval(expr), loop_shape)
            red = reducer(vals, axis=red_axes, keepdims=True)
            init = inits[j]
            if isinstance(init, _Uninit):
                raise InterpError("linalg.generic: 축소 초기값이 초기화되지 않은 텐서")
            full = pair(np.broadcast_to(red, tuple(1 if k in red_axes else b for k, b in enumerate(bounds))),
                        lift(init, out_map))
        # 반복 공간 → 출력 배열
        dims = [d for d in out_map if d is not None]
        sq = np.squeeze(np.asarray(full), axis=tuple(k for k in range(n_loops) if k not in dims)
                        ) if any(k not in dims for k in range(n_loops)) else np.asarray(full)
        order = sorted(dims)
        sq = np.transpose(sq, [order.index(d) for d in dims])
        return self.check_shape(op, np.reshape(sq, _shape(op.results[j].type)), j)

    def _body_op(self, o, bval):
        n = _n(o)
        if n == "arith.constant":
            return _const_value(o)
        if n in _BODY_BINARY:
            return _BODY_BINARY[n](bval(o.operands[0]), bval(o.operands[1]))
        if n in _BODY_UNARY:
            return _BODY_UNARY[n](bval(o.operands[0]))
        if n == "arith.truncf":
            return np.asarray(bval(o.operands[0]), dtype=np.float32).astype(DTYPE)
        if n in ("arith.extf", "arith.sitofp", "arith.uitofp"):
            return np.asarray(bval(o.operands[0]), dtype=DTYPE)
        if n == "arith.cmpf":
            p = _predicate(o)
            if p not in _CMPF:
                raise InterpError(f"arith.cmpf: 지원하지 않는 비교 {p}")
            return _CMPF[p](bval(o.operands[0]), bval(o.operands[1]))
        if n == "arith.select":
            return np.where(bval(o.operands[0]), bval(o.operands[1]), bval(o.operands[2]))
        raise InterpError(f"linalg.generic 본문에서 해석할 수 없는 연산: {n}")

    # NPU 특화 IR (IR_SPEC.md 4절) ───────────────────────────
    def op_rngd_gemm(self, op):
        a, b = self.read(op, 0), self.read(op, 1)
        if a.ndim != 2 or b.ndim != 2:
            raise InterpError("rngd.gemm: 피연산자는 2차원이어야 함")
        if _str_attr(op, "transpose_rhs") == "true":
            b = b.T
        if a.shape[1] != b.shape[0]:
            raise InterpError(f"rngd.gemm: K 불일치 A{list(a.shape)} × B{list(b.shape)} "
                              f"(transpose_rhs={_str_attr(op, 'transpose_rhs')})")
        return self.check_shape(op, _mm(a, b))

    def op_rngd_batch_gemm(self, op):
        a, b = self.read(op, 0), self.read(op, 1)
        if a.ndim != 3 or b.ndim != 3:
            raise InterpError("rngd.batch_gemm: 피연산자는 3차원이어야 함")
        if _str_attr(op, "transpose_rhs") == "true":
            b = np.swapaxes(b, 1, 2)
        if a.shape[2] != b.shape[1] or a.shape[0] != b.shape[0]:
            raise InterpError(f"rngd.batch_gemm: shape 불일치 A{list(a.shape)} × B{list(b.shape)}")
        return self.check_shape(op, _mm(a, b))

    def op_rngd_gemv(self, op):
        return self.check_shape(op, self.read(op, 0) @ self.read(op, 1))

    def op_rngd_dot_product(self, op):
        return self.check_shape(op, np.reshape(np.dot(self.read(op, 0), self.read(op, 1)),
                                               _shape(op.results[0].type)))

    def op_rngd_elementwise(self, op):
        kind = _str_attr(op, "op")
        n = len(op.operands)
        if kind in BINARY:
            if n != 2:
                raise InterpError(f"rngd.elementwise({kind}): 피연산자 2개가 필요하나 {n}개")
            a, b = self.read(op, 0), self.read(op, 1)
            try:
                r = BINARY[kind](a, b)
            except ValueError:
                raise InterpError(f"rngd.elementwise({kind}): 방송할 수 없는 shape {list(a.shape)}, {list(b.shape)}")
            return self.check_shape(op, r)
        if kind in UNARY:
            if n != 1:
                raise InterpError(f"rngd.elementwise({kind}): 피연산자 1개가 필요하나 {n}개")
            return self.check_shape(op, UNARY[kind](self.read(op, 0)))
        raise InterpError(f"rngd.elementwise: 명세에 없는 op = {kind!r}")

    def op_rngd_reduce(self, op):
        x = self.read(op, 0)
        want = _shape(op.results[0].type)
        if len(want) != x.ndim:
            raise InterpError("rngd.reduce: 입력과 결과의 차원 수가 다름 (축은 크기 1로 남아야 함)")
        axes = tuple(k for k, (i, o) in enumerate(zip(x.shape, want)) if i != o)
        if any(want[k] != 1 for k in axes):
            raise InterpError(f"rngd.reduce: 축소 축이 크기 1이 아님 {list(x.shape)} → {want}")
        kind = _str_attr(op, "op")
        f = {"sum": np.sum, "max": np.max}.get(kind)
        if f is None:
            raise InterpError(f"rngd.reduce: 명세에 없는 op = {kind!r}")
        return self.check_shape(op, f(x, axis=axes, keepdims=True))

    def op_rngd_transpose(self, op):
        x = self.read(op, 0)
        perm = _int_list_attr(op, "perm")
        if sorted(perm) != list(range(x.ndim)):
            raise InterpError(f"rngd.transpose: 잘못된 perm {perm}")
        return self.check_shape(op, np.transpose(x, perm))

    def op_rngd_broadcast(self, op):
        """IR_SPEC 4.8: broadcast_dims의 출력 축은 늘어나는 축(입력에서 크기 1이거나 없는 축),
        나머지 출력 축은 입력 축에 순서대로 대응한다."""
        x = self.read(op, 0)
        want = _shape(op.results[0].type)
        dims = _int_list_attr(op, "broadcast_dims")
        keep = [k for k in range(len(want)) if k not in dims]
        if x.ndim == len(want):
            shaped = x.shape
        elif x.ndim == len(keep):
            shaped = [1] * len(want)
            for i, k in enumerate(keep):
                shaped[k] = x.shape[i]
        else:
            shaped = None
        if shaped is None or any(shaped[d] != 1 for d in dims) or \
                any(shaped[k] != want[k] for k in keep):
            raise InterpError(f"rngd.broadcast: broadcast_dims {dims}로 {list(x.shape)} → {want}를 만들 수 없음")
        return np.broadcast_to(np.reshape(x, shaped), want).copy()

def find_func(module, name="forward"):
    for op in module.body.operations:
        if _n(op) == "func.func":
            sym = _str_attr(op, "sym_name")
            if sym == name or name is None:
                return op
    for op in module.body.operations:
        if _n(op) == "func.func":
            return op
    raise InterpError("func.func 없음")


def interpret(module, inputs: list) -> tuple[list[np.ndarray], InterpInfo]:
    it = _Interp(find_func(module), inputs)
    outs = []
    for i in range(len(it.ret.operands)):
        v = it.read(it.ret, i)
        outs.append(np.asarray(v))
    return outs, it.info


def compare(actual, reference, rel_tol: float = REL_TOL) -> dict:
    a = np.asarray(actual, dtype=DTYPE)
    r = np.asarray(reference, dtype=DTYPE)
    if a.shape != r.shape:
        return {"passed": False, "rel": None, "max_diff": None, "ref_max": None,
                "reason": f"shape 불일치 {list(a.shape)} ≠ {list(r.shape)}"}
    if not np.all(np.isfinite(a)):
        return {"passed": False, "rel": None, "max_diff": None, "ref_max": None,
                "reason": f"해석 결과에 NaN·Inf {int(np.sum(~np.isfinite(a)))}개"}
    max_diff = float(np.max(np.abs(a - r))) if a.size else 0.0
    ref_max = float(np.max(np.abs(r))) if r.size else 0.0
    rel = max_diff / max(ref_max, 1e-6)
    return {"passed": rel <= rel_tol, "rel": rel, "max_diff": max_diff, "ref_max": ref_max,
            "reason": f"상대 오차 {rel * 100:.2e}% (최대 오차 {max_diff:.3g} / 기준 최대값 {ref_max:.3g}, "
                      f"기준 {rel_tol * 100:g}%)"}
