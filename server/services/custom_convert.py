"""
사용자 정의 모델 변환·분석 — 입력한 PyTorch 코드로 IR 변환, Level 1-2, Level 3를 수행합니다.

기존 verify_router.py의 custom_convert 흐름을 옮긴 것으로, 응답 JSON 구조는 그대로입니다.

보안 주의: 입력 코드는 그대로 실행됩니다. 아래 키워드 검사는 실수를 막기 위한 최소한의 장치일 뿐
보안 경계가 아닙니다(2차 자체 점검 F-20에서 우회 확인). v0.8.0부터 서버(API)에서는 다음을 적용합니다.
  - 실행 잠금을 먼저 잡은 뒤 실행 (동시 요청이 겹치지 않음)
  - 별도 프로세스에서 실행하고 시간 제한(RNGD_CUSTOM_TIMEOUT, 기본 900초)을 넘으면 프로세스 그룹 종료
  - RNGD_CUSTOM_CODE=0이면 사용자 코드 실행을 끔
v0.9.0부터 컨테이너 격리를 쓸 수 있습니다(F-20 근본 조치, RNGD_CUSTOM_SANDBOX=docker).
  - 사용자 코드와 그 분석(Level 1-2, Level 3)을 공개 이미지의 새 컨테이너에서 실행하고 끝나면 지웁니다.
  - 네트워크 없음, 호스트 폴더 연결 없음, 권한(capability) 모두 제거, 권한 상승 금지, 프로세스 수·메모리·CPU 제한.
  - 커널은 이미지에 미리 컴파일된 사용자 모델용 커널(custom_verify_*, pilot_golden_ffn_gate)로 실행합니다.
  - 컨테이너를 시작할 수 없으면 같은 프로세스·별도 프로세스로 대신 실행하지 않고 오류로 끝냅니다(실패 기본값).
외부에 공개하는 서버는 RNGD_CUSTOM_SANDBOX=docker와 접근 토큰을 함께 쓰십시오. 기본값(process)은 v0.8.0과 같은
별도 프로세스 실행으로, 서버 파일 읽기를 막지 못합니다. CLI(server.cli convert)는 본인 PC에서
본인 코드를 실행하는 용도라 같은 프로세스에서 실행합니다.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter

from server import storage
from server.services.preset_verify import filter_dense_constants

_BLOCKED = ["os.system", "subprocess", "shutil.rmtree", "open(", "__import__",
            "eval(", "exec(", "compile(", "globals(", "locals(",
            "sys.exit", "os.remove", "os.unlink", "os.rmdir",
            "pathlib", "socket", "requests", "urllib"]

# 연산 종류별 검증 근거 — 기본 모델(Llama-3.1 8B Decoder Layer 구조, 기본 규모)의 최근 Level 3 결과에서
# 읽는다 (v0.8.0, 2차 자체 점검 F-26: 이전에는 코드에 고정한 값이라 재측정 결과를 따라가지 않았음).
# (사용자 모델 자체의 Level 3 결과는 level3 항목에 따로 있다)
_NPU_REF_SOURCE = {  # NPU dialect 연산 → (기본 모델 Level 3 모듈, 설명)
    "rngd.gemm": ("FFN (SwiGLU)", "기본 모델 FFN(SwiGLU) Level 3 — gemm 커널"),
    "rngd.batch_gemm": ("Attention", "기본 모델 Attention Level 3 — batch_gemm 커널"),
    "rngd.elementwise": ("RMSNorm", "기본 모델 RMSNorm Level 3 — 원소 단위 커널. 활성화 함수(SiLU·GELU·ReLU)는 이 모델의 Level 3에서 따로 검증"),
    "rngd.reduce": ("RMSNorm", "기본 모델 RMSNorm Level 3 — 커널 안의 축소(합)를 NPU에서 계산. 독립된 reduce 연산은 CPU 대체 처리"),
}
_NPU_REF_FIXED = {"rngd.broadcast": {"max_diff": None, "rel_err_pct": 0.0, "source": "데이터 확장 (계산 없음)"}}


def _npu_ref_table() -> dict:
    from server.services.preset_verify import load_cache
    data = load_cache("sim_small") or {}
    l3 = data.get("level3") or {}
    by_module = {c.get("module"): c for c in l3.get("checks", []) if c.get("status", "PASS") == "PASS" and c.get("passed")}
    when = data.get("_cached_at", "")[:16].replace("T", " ")
    table = dict(_NPU_REF_FIXED)
    for op, (module, desc) in _NPU_REF_SOURCE.items():
        c = by_module.get(module)
        if c and c.get("rel_err_pct") is not None:
            table[op] = {"max_diff": c.get("max_diff"), "rel_err_pct": c["rel_err_pct"],
                         "source": f"{desc}, 상대 오차 {c['rel_err_pct']:.4g}% (기본 규모 검증 {when})"}
    return table


# NPU 커널로 검증하지 않은 연산에 함께 표시하는 설명 (검증 근거 표의 「NPU 미검증」 옆)
_NPU_UNVERIFIED_NOTE = {
    "rngd.transpose": "전치 변환 규칙(축 순서)은 Release마다 데이터 배치 점검(layout_check)으로 확인",
}


class InputError(Exception):
    """사용자 입력 코드의 문제 — 메시지를 그대로 화면에 보여줍니다."""


def prepare(code: str):
    """입력 코드를 검사·실행해 (model, x)를 돌려줍니다."""
    if not code.strip():
        raise InputError("코드가 비어있습니다.")
    lowered = code.lower()
    for word in _BLOCKED:
        if word.lower() in lowered:
            raise InputError(f"보안: '{word}' 사용이 제한됩니다. PyTorch nn.Module 정의와 텐서 생성만 허용됩니다.")
    if "nn.Module" not in code and "nn.Sequential" not in code:
        raise InputError("nn.Module 또는 nn.Sequential을 상속하는 모델 클래스가 필요합니다.")
    if "model" not in code:
        raise InputError("model 변수가 정의되어야 합니다. 예: model = MyModel()")

    namespace: dict = {}
    exec(code, namespace)  # noqa: S102 — 로컬 실행 전용 (모듈 설명 참고)
    model, x = namespace.get("model"), namespace.get("x")
    if model is None or x is None:
        raise InputError("코드에 model과 x 변수가 정의되어야 합니다.")
    model.eval()
    return model, x


def _level12(model, x) -> dict:
    """RefBackend로 linalg IR을 실행해 PyTorch 출력과 비교"""
    try:
        import numpy as np
        import torch_mlir
        from torch_mlir_e2e_test.linalg_on_tensors_backends.refbackend import RefBackendLinalgOnTensorsBackend

        backend = RefBackendLinalgOnTensorsBackend()
        compiled = torch_mlir.compile(model, (x,), output_type="linalg-on-tensors", use_make_fx=True)
        loaded = backend.load(backend.compile(compiled))
        ref_out = loaded.forward(x.numpy())
        pt_out = model(x).detach().numpy()
        max_diff = float(np.max(np.abs(ref_out - pt_out)))
        mean_diff = float(np.mean(np.abs(ref_out - pt_out)))
        rel_err = max_diff / max(float(np.max(np.abs(pt_out))), 1e-10) * 100
        # 기본 모델 Level 1-2와 같은 상대 기준 (2차 자체 점검 F-08: 이전에는 출력 크기와 무관한 절대값 0.01)
        return {"passed": bool(np.isfinite(rel_err)) and rel_err < 1e-2, "criterion": "상대 오차 < 0.01%",
                "max_diff": round(max_diff, 10), "mean_diff": round(mean_diff, 10),
                "rel_err_pct": round(rel_err, 6), "output_shape": list(pt_out.shape),
                "_linalg_fn": loaded.forward}
    except Exception as e:  # noqa: BLE001
        return {"passed": False, "error": str(e)}


def _group_unsupported(report: dict) -> list[dict]:
    """미지원 연산을 복합 연산 단위로 묶습니다 (generic 내부 연산의 중복 집계 제거)."""
    groups, body_ops_set = [], set()
    for name, reason in report.get("UNKNOWN", []):
        if name == "linalg.generic" and "미분류 body:" in reason:
            body_str = reason.split("미분류 body: ")[1]
            try:
                body_ops = ast.literal_eval(body_str)
            except Exception:  # noqa: BLE001
                body_ops = [body_str]
            body = set(body_ops)
            if "math.erf" in body:
                label = "GELU"
            elif "math.tanh" in body:
                label = "GELU(tanh 근사)" if "math.exp" not in body else "Tanh 복합"
            elif {"math.exp", "arith.addf", "arith.divf"} <= body:
                label = "Sigmoid"
            elif "math.exp" in body:
                label = "Exp 복합"
            elif "math.log" in body:
                label = "Log 복합"
            else:
                label = "복합 연산"
            groups.append({"type": "group", "label": label, "body": body_ops,
                           "reason": f"linalg.generic 내부에 {len(body_ops)}개 연산으로 구성된 복합 연산. 현재 변환 규칙 미등록."})
            body_ops_set.update(body_ops)
        else:
            groups.append({"type": "single", "name": name, "reason": reason})

    for name, reason in report.get("CPU_FALLBACK", []):
        if name not in body_ops_set:
            groups.append({"type": "single", "name": name, "reason": reason})
        else:
            body_ops_set.discard(name)  # 이미 그룹에 포함된 연산은 한 번만 차감
    return groups


def _npu_refs(report: dict) -> tuple[list[dict], bool]:
    used: dict[str, int] = {}
    for name, _ in report.get("CONVERTED", []):
        used[name] = used.get(name, 0) + 1
    refs, all_verified = [], True
    table = _npu_ref_table()
    for op, count in sorted(used.items()):
        ref = table.get(op)
        if ref:
            refs.append({"op": op, "count": count, "max_diff": ref["max_diff"],
                         "rel_err_pct": ref.get("rel_err_pct"), "source": ref["source"], "verified": True})
        else:
            refs.append({"op": op, "count": count, "max_diff": -1,
                         "source": _NPU_UNVERIFIED_NOTE.get(op, "미검증"), "verified": False})
            all_verified = False
    return refs, all_verified


_ACT_LABEL = {"gelu": "GELU (elementwise)", "relu": "ReLU (elementwise)"}


def _mark_uncaptured(level3: dict, rngd_ir: str) -> None:
    """NPU 특화 IR에는 있으나 Level 3 캡처(nn 모듈·F 함수)로 잡지 못한 활성화 함수를 「검증 안 됨」으로
    결과에 추가한다 (2차 자체 점검 F-19·F-24). 예: torch.relu, torch.clamp(min=0), x.relu()"""
    from rngd_pipeline.custom_npu_verify import summarize
    in_ir = Counter(re.findall(r'rngd\.elementwise"[^\n]*?op = "(gelu|relu)"', rngd_ir))
    captured = Counter(r.get("op_type") for r in level3.get("results", []))
    for act, n_ir in sorted(in_ir.items()):
        missing = n_ir - captured.get(_ACT_LABEL[act], 0)
        for i in range(max(missing, 0)):
            level3["results"].append({
                "layer": f"(IR의 {act} 연산 {i + 1})", "type": act.upper(), "shape": "",
                "op_type": _ACT_LABEL[act], "npu_result": None,
                "reason": "NPU 특화 IR에는 있으나 Level 3 캡처(nn 모듈·F 함수 호출) 대상이 아닌 표기 — "
                          "Level 3 검증 안 됨 (torch.relu, torch.clamp(min=0), x.relu() 등)",
            })
    level3["summary"] = {**level3.get("summary", {}), **summarize(level3.get("results", []))}


def analyze(model, x, code: str, started: float, save: bool = True) -> dict:
    """save=False면 실행 이력을 저장하지 않고 결과의 _run_record에 담는다 (격리 실행: 호스트가 저장)."""
    """IR 변환과 3단계 검증. 호출하는 쪽에서 실행 잠금을 잡고 있어야 합니다."""
    import torch_mlir
    from torch_mlir.ir import Context, Module
    from rngd_pipeline.e2e_pipeline import (detect_fusion_patterns, extract_dataflow,
                                            insert_optimization_markers, mark_remaining,
                                            rewrite_to_rngd)

    compiled = torch_mlir.compile(model, (x,), output_type="linalg-on-tensors", use_make_fx=True)
    module = Module.parse(str(compiled), Context())
    rewrite_to_rngd(module)

    level12 = _level12(model, x)
    # Level 2.5: 변환된 NPU 특화 IR을 명세대로 해석 실행해 linalg 실행 결과와 비교 (v0.9.1 — v0.9.0은 기본 모델에만 적용)
    from rngd_pipeline.verify_transform import _level25_check
    l25 = _level25_check(module, x, level12.pop("_linalg_fn", None), model)
    level12["level25"] = {"name": l25.name, "passed": l25.passed, "expected": l25.expected, "actual": l25.actual}
    level12["passed"] = bool(level12.get("passed")) and l25.passed
    report = mark_remaining(module)

    fusion_dict: dict[str, int] = {}
    dataflow, fusion_groups = [], []
    try:
        dataflow = extract_dataflow(module)
        fusion_groups = detect_fusion_patterns(dataflow)
        for fg in fusion_groups:
            fusion_dict[fg.name] = fusion_dict.get(fg.name, 0) + 1
        insert_optimization_markers(module, fusion_groups)
    except Exception:  # noqa: BLE001
        fusion_dict = {}

    # 예시 기반 패턴 식별: 규칙 기반 결과는 그대로 두고 나란히 실행해 비교만 기록 (실패해도 기존 결과에 영향 없음)
    pattern_templates: dict = {}
    if dataflow:
        try:
            from rngd_pipeline.pattern_templates import report as template_report
            pattern_templates = template_report(dataflow, fusion_groups)
        except Exception as e:  # noqa: BLE001
            pattern_templates = {"error": f"{type(e).__name__}: {e}"}

    groups = _group_unsupported(report)
    from rngd_pipeline.e2e_pipeline import conversion_coverage
    coverage, converted, _ = conversion_coverage(report)
    coverage = round(coverage, 1)
    marker_summary = {k: len(v) for k, v in report.items() if v}

    linalg_ir, rngd_ir = str(compiled), str(module)
    refs, all_verified = _npu_refs(report)

    try:
        from rngd_pipeline.custom_npu_verify import verify_custom_model_full
        level3 = verify_custom_model_full(model, x)
    except Exception as e:  # noqa: BLE001
        level3 = {"error": str(e), "results": [],
                  "summary": {"total": 0, "tested": 0, "passed": 0, "skipped": 0, "status": "실패", "all_passed": False}}
    else:
        _mark_uncaptured(level3, str(module))

    result = {
        "converted_count": converted,
        "coverage_pct": coverage,
        "unsupported": groups,
        "unsupported_count": len(groups),
        "markers": marker_summary,
        "fusion": fusion_dict,
        "pattern_templates": pattern_templates,
        "level12": level12,
        "npu_ref": {"refs": refs, "all_verified": all_verified,
                    "basis": "기본 모델 Level 3 (Llama-3.1 8B Decoder Layer 구조, 기본 규모, furiosa-opt 0.10) — Release마다 다시 검증"},
        "elapsed_s": round(time.time() - started, 2),
        "ir": {
            "linalg_preview": "\n".join(
                line if "dense<" not in line else line[: line.index("dense<")] + "dense<...> (가중치 상수 생략)"
                for line in linalg_ir.split("\n")
            )[:3000],
            "linalg_lines": linalg_ir.count("\n"),
            "rngd_preview": rngd_ir[:2000],
            "rngd_lines": rngd_ir.count("\n"),
            "rngd_ops": [line.strip() for line in rngd_ir.split("\n") if "rngd." in line],
            "rngd_ir_full": filter_dense_constants(rngd_ir),
            "linalg_ir_full": filter_dense_constants(linalg_ir),
        },
        "marker_details": {k: [{"name": n, "reason": r} for n, r in v] for k, v in report.items() if v},
        "level3": level3,
    }

    summary = level3.get("summary", {}) if isinstance(level3, dict) else {}
    record = {
        "model_name": "커스텀 모델",
        "model_type": "custom",
        "model_sub_type": "user_defined",
        "model_code_hash": hashlib.md5(code.encode()).hexdigest()[:12],
        "model_code": code[:5000],
        "coverage_pct": coverage,
        "converted_count": converted,
        "total_count": converted + len(groups),
        "pass_l12": 1 if level12.get("passed") else 0,
        "total_l12": 1,
        "pass_l3": summary.get("passed", 0),
        "total_l3": summary.get("total", summary.get("tested", 0)),
        "fusion": fusion_dict,
        "markers": marker_summary,
        "rngd_ir": filter_dense_constants(rngd_ir),
        "linalg_ir": filter_dense_constants(linalg_ir),
    }
    if save:
        storage.save_run(record)
    else:
        result["_run_record"] = record
    return result


# ── 서버(API)용 격리 실행 (v0.8.0, 2차 자체 점검 F-20 단기 조치) ─────────────

def enabled() -> bool:
    return os.environ.get("RNGD_CUSTOM_CODE", "1").strip() not in ("0", "false", "off")


def sandbox_mode() -> str:
    """사용자 코드 격리 방식: process(별도 프로세스, 기본) | docker(컨테이너 격리)"""
    m = os.environ.get("RNGD_CUSTOM_SANDBOX", "process").strip().lower()
    return m if m in ("process", "docker") else "invalid"


def sandbox_image() -> str:
    from rngd_pipeline import __version__
    minor = ".".join(__version__.split(".")[:2])
    return os.environ.get("RNGD_CUSTOM_SANDBOX_IMAGE", f"ghcr.io/soadri/ai-model-ir-pipeline:{minor}")


def sandbox_command(name: str) -> list[str]:
    """컨테이너 격리 실행 명령. 호스트 폴더·네트워크를 연결하지 않는다."""
    return [
        os.environ.get("RNGD_DOCKER_BIN", "docker"), "run", "--rm", "-i", "--name", name,
        "--network", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", os.environ.get("RNGD_CUSTOM_SANDBOX_PIDS", "256"),
        "--memory", os.environ.get("RNGD_CUSTOM_SANDBOX_MEMORY", "8g"),
        "--cpus", os.environ.get("RNGD_CUSTOM_SANDBOX_CPUS", "2"),
        "-e", "RNGD_KERNEL_BACKEND=local", "-e", "RNGD_CUSTOM_CODE=1",
        sandbox_image(), "python", "-m", "server.services.custom_worker",
    ]


def run_isolated(code: str, timeout: int | None = None) -> dict:
    """사용자 코드를 격리해 실행한다(RNGD_CUSTOM_SANDBOX). 호출하는 쪽이 실행 잠금을 잡고 있어야 한다."""
    if not enabled():
        return {"error": "이 서버에서는 사용자 코드 실행이 꺼져 있습니다 (RNGD_CUSTOM_CODE=0)."}
    mode = sandbox_mode()
    if mode == "invalid":
        return {"error": "RNGD_CUSTOM_SANDBOX 값이 올바르지 않습니다 (process 또는 docker). 사용자 코드를 실행하지 않았습니다."}
    timeout = timeout or int(os.environ.get("RNGD_CUSTOM_TIMEOUT", "900"))
    from rngd_pipeline import config
    name = f"rngd-custom-{uuid.uuid4().hex[:12]}"
    if mode == "docker":
        cmd, cwd = sandbox_command(name), None
    else:
        cmd, cwd = [sys.executable, "-m", "server.services.custom_worker"], str(config.PROJECT_ROOT)
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
    except OSError as e:
        return {"error": f"사용자 코드 격리 실행을 시작하지 못했습니다 ({mode}): {e}. 코드를 실행하지 않았습니다."}
    try:
        out, err = proc.communicate(code, timeout=timeout)
    except subprocess.TimeoutExpired:
        if mode == "docker":
            subprocess.run([cmd[0], "kill", name], capture_output=True, timeout=30)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return {"error": f"실행 시간 제한({timeout}초)을 넘어 중단했습니다."}
    for line in reversed((out or "").splitlines()):
        if line.startswith(_RESULT_MARK):
            result = json.loads(line[len(_RESULT_MARK):])
            if isinstance(result, dict) and isinstance(result.get("_run_record"), dict):
                storage.save_run(result.pop("_run_record"))      # 격리 실행 결과의 이력은 호스트 저장소에 남김
            if isinstance(result, dict):
                result.setdefault("sandbox", {"mode": mode, **({"image": sandbox_image()} if mode == "docker" else {})})
            return result
    tail = "\n".join((err or out or "").strip().splitlines()[-3:])
    if mode == "docker":
        return {"error": f"컨테이너 격리 실행이 결과 없이 끝났습니다 (종료 코드 {proc.returncode}, 이미지 {sandbox_image()}). "
                         f"이미지가 있는지 확인하세요(docker pull). {tail}"}
    return {"error": f"사용자 코드 실행 프로세스가 결과 없이 끝났습니다 (종료 코드 {proc.returncode}). {tail}"}


_RESULT_MARK = "@@RNGD_RESULT@@ "


def worker_main() -> int:
    code = sys.stdin.read()
    started = time.time()
    try:
        model, x = prepare(code)
        result = analyze(model, x, code, started, save=False)   # 이력은 호스트(run_isolated)가 저장
    except InputError as e:
        result = {"error": str(e)}
    except Exception as e:  # noqa: BLE001 — 사용자 코드 실행 오류
        result = {"error": f"{type(e).__name__}: {e}"}
    sys.stdout.write("\n" + _RESULT_MARK + json.dumps(result, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()
    return 0
