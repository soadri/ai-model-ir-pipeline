"""
회귀 시험 (v0.8.0, 2차 자체 점검 F-16·F-17·F-19 조치) — PyTorch·torch-mlir가 있는 환경(체험 이미지)에서 실행

    python tests/regression.py                 # 이미지 안: 실제 커널 실행
    python tests/regression.py --fake-kernels  # 커널 없이 Python 경로만 (개발 환경)

1. 혼동 식 19종: 모양이 비슷한 다른 식을 GELU·ReLU로 합치지 않음 (2차 점검 C3-02, F-17의 임계값 ReLU 포함)
2. ReLU·GELU 표기 6종: 모두 단일 연산으로 변환 (C3-03)
3. 돌연변이 M-02(rsqrt 변환 규칙 삭제): 기본 모델 Level 1-2가 실패해야 함 (F-16)
4. 사용자 모델에 시험할 수 없는 Linear가 섞이면 「부분 검증」이고 all_passed가 아님 (F-19)
5. torch.relu로 쓴 활성화 함수는 「검증 안 됨」으로 드러남 (F-19·F-24)
6. 돌연변이 M-01(덧셈→뺄셈 대응)·M-03(transpose_rhs 누락)·M-13(상수 값 변경)은 Level 2.5가 실패해야 함 (F-15·F-32)
"""
from __future__ import annotations

import math
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("RNGD_VAR_DIR", tempfile.mkdtemp(prefix="rngd-reg-"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, name: str, detail: str = "") -> None:
    print(f"  {'✓' if cond else '✗'} {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def install_fake_kernels() -> None:
    """커널 대신 오차 0의 측정값을 돌려주는 가짜 백엔드 (Python 경로 시험용)"""
    import json
    from rngd_pipeline import kernel_backend, registry

    def fake(bin_name, timeout=None, inputs=None):
        lines = []
        for t, info in registry.load_judgment_targets().items():
            if info["kernel_bin"] != bin_name:
                continue
            n = 64
            for name, payload in (inputs or {}).items():
                if "expected" in name and (t in name or bin_name == "pilot_golden_ffn_gate"):
                    n = len(payload) // (2 if bin_name == "pilot_golden_ffn_gate" else 4)
            lines.append("RNGD_MEASURE " + json.dumps({"name": t, "n_expected": n, "n_actual": n, "n_compared": n,
                                                        "nonfinite": 0, "max_diff": 0.0, "ref_max": 1.0}))
        return True, "\n".join(lines + ["test result: ok. 1 passed"]), {}

    kernel_backend.run_kernel = fake


def ir_ops(fn, shape=(2, 8)):
    import torch_mlir
    from torch_mlir.ir import Context, Module
    from rngd_pipeline.e2e_pipeline import rewrite_to_rngd

    class L(nn.Module):
        def __init__(self, f):
            super().__init__()
            self.f = f

        def forward(self, x):
            return self.f(x)

    m = Module.parse(str(torch_mlir.compile(L(fn).eval(), (torch.randn(*shape),),
                                            output_type="linalg-on-tensors", use_make_fx=True)), Context())
    rewrite_to_rngd(m)
    return re.findall(r'rngd\.elementwise"[^\n]*?op = "([a-z_0-9]+)"', str(m))


def main(argv: list[str]) -> int:
    if "--fake-kernels" in argv:
        install_fake_kernels()
        print("(가짜 커널 백엔드 사용: Python 경로만 시험)")

    s2 = math.sqrt(2.0)
    print("1. 혼동 식: GELU·ReLU로 잘못 합치지 않음")
    confusers = [
        ("다른 상수 GELU (÷1.5)", lambda x: x * 0.5 * (1 + torch.erf(x / 1.5)), "gelu"),
        ("0.6 GELU", lambda x: x * 0.6 * (1 + torch.erf(x / s2)), "gelu"),
        ("x 대신 2x를 곱한 GELU", lambda x: 2 * x * 0.5 * (1 + torch.erf(x / s2)), "gelu"),
        ("erf에 다른 입력", lambda x: x * 0.5 * (1 + torch.erf((x + 1) / s2)), "gelu"),
        ("1 대신 2를 더한 GELU", lambda x: x * 0.5 * (2 + torch.erf(x / s2)), "gelu"),
        ("max(x, 1)", lambda x: torch.clamp(x, min=1), "relu"),
        ("Leaky ReLU", F.leaky_relu, "relu"),
        ("clamp(max=0)", lambda x: torch.clamp(x, max=0), "relu"),
        ("ReLU6", F.relu6, "relu"),
        ("Hardtanh", F.hardtanh, "relu"),
        ("ELU", F.elu, "relu"),
        ("abs", torch.abs, "relu"),
        ("where(x>1, x, 0)", lambda x: torch.where(x > 1, x, torch.zeros_like(x)), "relu"),
        ("threshold(x, 1, 0)", lambda x: F.threshold(x, 1.0, 0.0), "relu"),
        ("threshold(x, -1, 0)", lambda x: F.threshold(x, -1.0, 0.0), "relu"),
        ("where(x>0, x, 1)", lambda x: torch.where(x > 0, x, torch.ones_like(x)), "relu"),
        ("where(x>0, 0, x)", lambda x: torch.where(x > 0, torch.zeros_like(x), x), "relu"),
        ("where(x<0, x, 0)", lambda x: torch.where(x < 0, x, torch.zeros_like(x)), "relu"),
        ("x·sigmoid(x)", lambda x: x * torch.sigmoid(x), "gelu"),
    ]
    for name, fn, bad in confusers:
        try:
            ops = ir_ops(fn)
            check(bad not in ops, f"{name} → {bad} 아님", f"생성 연산 {ops}")
        except Exception as e:  # noqa: BLE001
            check(False, name, f"변환 오류 {type(e).__name__}: {str(e)[:80]}")

    print("2. 표기 형태별 변환")
    for name, fn, want in [("nn.ReLU", nn.ReLU(), "relu"), ("F.relu", F.relu, "relu"), ("torch.relu", torch.relu, "relu"),
                           ("clamp(min=0)", lambda x: torch.clamp(x, min=0), "relu"), ("x.relu()", lambda x: x.relu(), "relu"),
                           ("nn.GELU", nn.GELU(), "gelu")]:
        ops = ir_ops(fn)
        check(ops == [want], f"{name} → {want}", f"생성 연산 {ops}")

    print("3. 돌연변이 M-02 (rsqrt 변환 규칙 삭제) → 기본 모델 Level 1-2 실패")
    from server.services import preset_verify
    import rngd_pipeline.e2e_pipeline as e2e
    base = preset_verify.run_level12("sim_small")
    check(base["all_passed"], f"원래 규칙: Level 1-2 {base['pass_count']}/{len(base['checks'])}")
    tables = [t for t in (e2e.MATH_UNARY_OPS, e2e.UNARY_OPS) if "math.rsqrt" in t]
    saved = [t.pop("math.rsqrt") for t in tables]
    try:
        mut = preset_verify.run_level12("sim_small")
    finally:
        for t, v in zip(tables, saved):
            t["math.rsqrt"] = v
    failed = [c["name"] for c in mut["checks"] if not c["passed"]]
    check(not mut["all_passed"], f"rsqrt 규칙 삭제: Level 1-2 {mut['pass_count']}/{len(mut['checks'])}, 실패 {failed}")

    print("6. NPU 특화 IR 의미 돌연변이 → Level 2.5 실패 (F-15·F-32)")
    import rngd_pipeline.verify_transform as vt
    L25 = "NPU 특화 IR 수치 의미 (Level 2.5)"

    def level25(res):
        return next((c for c in res["checks"] if c["name"] == L25), None)

    c = level25(base)
    check(c is not None and c["passed"], f"원래 규칙: Level 2.5 통과", c["actual"] if c else "항목 없음")

    def run_with_rewrite(post):
        orig = vt.rewrite_to_rngd

        def mutated(module):
            out = orig(module)
            post(module)
            return out
        vt.rewrite_to_rngd = mutated
        try:
            return preset_verify.run_level12("sim_small")
        finally:
            vt.rewrite_to_rngd = orig

    def walk(module):
        stack = [module.operation]
        while stack:
            o = stack.pop()
            yield o
            for r in o.regions:
                for b in r.blocks:
                    stack.extend(x.operation for x in b.operations)

    e2e.ARITH_BINARY_OPS["arith.addf"] = "sub"
    try:
        mut = preset_verify.run_level12("sim_small")
    finally:
        e2e.ARITH_BINARY_OPS["arith.addf"] = "add"
    c = level25(mut)
    check(c is not None and not c["passed"], "M-01 덧셈→뺄셈 대응: Level 2.5 실패" + (f" — {c['actual'][:90]}" if c else ""), c["actual"] if c else "항목 없음")

    def drop_transpose(module):
        for o in walk(module):
            if o.name == "rngd.gemm" and "transpose_rhs" in o.attributes:
                del o.attributes["transpose_rhs"]
    c = level25(run_with_rewrite(drop_transpose))
    check(c is not None and not c["passed"], "M-03 transpose_rhs 누락: Level 2.5 실패" + (f" — {c['actual'][:90]}" if c else ""), c["actual"] if c else "항목 없음")

    def change_const(module):
        from torch_mlir.ir import DenseElementsAttr, FloatAttr, RankedTensorType
        for o in walk(module):
            if o.name == "rngd.elementwise" and str(o.attributes["op"]) == '"div"':
                src = o.operands[1].owner
                if hasattr(src, "operation") and src.operation.name == "arith.constant":
                    ty = o.operands[1].type
                    with o.location:
                        src.operation.attributes["value"] = DenseElementsAttr.get_splat(
                            ty, FloatAttr.get(RankedTensorType(ty).element_type, 17.0))
                    return
    c = level25(run_with_rewrite(change_const))
    check(c is not None and not c["passed"], "M-13 상수 값 변경(RMSNorm 평균 ÷16→÷17): Level 2.5 실패" + (f" — {c['actual'][:90]}" if c else ""),
          c["actual"] if c else "항목 없음")

    print("4·5. 사용자 모델 Level 3 집계 (부분 검증)")
    from rngd_pipeline.custom_npu_verify import verify_custom_model_full
    from server.services.custom_convert import _mark_uncaptured

    class Mixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(64, 64, bias=False)
            self.c = nn.Linear(100, 700, bias=False)   # 지원하지 않는 크기 → 시험 못함

        def forward(self, x):
            return self.a(x).sum() + self.c(torch.zeros(1, 8, 100)).sum()

    r = verify_custom_model_full(Mixed().eval(), torch.randn(1, 8, 64))
    s = r["summary"]
    check(s["status"] == "부분 검증" and not s["all_passed"],
          f"시험 못 한 Linear 포함 → {s['status']} (시험 {s['tested']}, 통과 {s['passed']}, 안 됨 {s['skipped']})")

    class TorchRelu(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(64, 64, bias=False)

        def forward(self, x):
            return torch.relu(self.a(x))

    import torch_mlir
    from torch_mlir.ir import Context, Module
    from rngd_pipeline.e2e_pipeline import rewrite_to_rngd
    model, x = TorchRelu().eval(), torch.randn(1, 8, 64)
    m = Module.parse(str(torch_mlir.compile(model, (x,), output_type="linalg-on-tensors", use_make_fx=True)), Context())
    rewrite_to_rngd(m)
    r = verify_custom_model_full(model, x)
    _mark_uncaptured(r, str(m))
    s = r["summary"]
    check(s["status"] == "부분 검증" and s["skipped"] == 1, f"torch.relu → 검증 안 됨 1개, {s['status']}")

    print(f"\n{'회귀 시험 모두 통과' if not FAILS else f'실패 {len(FAILS)}건: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
