"""
기본 모델(Llama-3.1 8B Decoder Layer) 통합 검증 — Level 1-2, Level 3, IR 미리보기.

기존 verify_router.py의 ir_verify / npu_verify / _do_all_verify 흐름을 한곳에 모은 것으로,
응답 JSON 구조와 각 단계의 계산 방식은 그대로 유지합니다. 바뀐 점은 다음과 같습니다.

  - 경로·커널 실행은 config / kernel_backend를 통해서만 접근
  - 저장하는 커널 소스는 실제로 실행한 커널 디렉토리(config.KERNEL_DIR)에서 읽음
  - 스냅샷 비교는 RNGD_SNAPSHOT_DIR가 지정된 경우에만 수행
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from rngd_pipeline import config
from server import storage

# 검증 규모별 모델 구성 (dim, hidden, n_heads, n_kv_heads, head_dim, seq)
SCALES = {
    "sim_small": dict(dim=16, hidden=8, n_heads=1, n_kv_heads=1, head_dim=16, seq=8),
    "sim_mid": dict(dim=64, hidden=128, n_heads=8, n_kv_heads=2, head_dim=8, seq=8),
    # 실규모는 인과 마스크를 적용한다 (v0.10.0). 기본·중간 규모는 마스크 없이 그대로 두며(IR 연산 49·52개),
    # v0.11.0부터 두 규모의 Level 3 커널·기준 데이터도 같은 모델(마스크 없음)에서 만든다.
    "sim_full": dict(dim=4096, hidden=14336, n_heads=32, n_kv_heads=8, head_dim=128, seq=8, causal=True),
}
DEFAULT_SCALE = "sim_small"

# 기본 모델 Level 1-2 기대값 (2차 자체 점검 F-16): 사용자 모델용 공통 기준(커버리지 80% 등) 대신
# 기본 모델은 알려진 결과와 정확히 같아야 통과한다. 규모와 관계없이 같은 Decoder Layer 구조이므로
# 기대값도 같다. 복합 패턴 구성이 바뀌면 이 값을 함께 고치고 변경 이력(CHANGELOG)에 사유를 남긴다.
LEVEL12_EXPECT = {
    "coverage_pct": 100.0,
    "unknown": 0,
    "fusion": {"RMSNORM": 2, "SOFTMAX": 1, "SILU": 1, "RESIDUAL": 2, "ATTENTION": 1, "FFN": 1},
}

# Level 3 결과와 함께 저장하는 커널: 모듈명 → 검증 프로파일의 커널 키
_SNAPSHOT_DIR = os.environ.get("RNGD_SNAPSHOT_DIR")


def _scale(scale: str) -> dict:
    return SCALES.get(scale, SCALES[DEFAULT_SCALE])


def build_base_model(scale: str = DEFAULT_SCALE):
    """기본 모델과 예시 입력을 만든다 — Level 1-2, IR 미리보기, 실규모 기준 데이터 생성이 모두 이 함수를 쓴다.

    seed 고정 (2차 자체 점검 F-05): 실행마다 가중치·입력이 같다. 순서(seed → 모델 → 입력)를 바꾸면
    가중치·입력이 달라지므로, 바꾸면 세 규모의 기준 데이터를 다시 만들어야 한다(kernels/tools/gen_decoder_data.py).
    기존 대시보드 기준 모델 구성 유지: seq 길이만큼의 RoPE 버퍼, n_rep=1이어도 KV 반복.
    """
    import torch
    from rngd_pipeline.models import LlamaDecoderLayer
    sd = _scale(scale)
    torch.manual_seed(42)
    model = LlamaDecoderLayer(sd["dim"], sd["hidden"], sd["n_heads"], sd["n_kv_heads"],
                              sd["head_dim"], sd["seq"], always_repeat_kv=True, causal=sd.get("causal", False))
    model.eval()
    x = torch.randn(1, sd["seq"], sd["dim"])
    return model, x


def filter_dense_constants(ir_text: str) -> str:
    """IR 텍스트에서 dense<...> 가중치 상수를 생략해 구조만 남깁니다."""
    out = []
    for line in ir_text.splitlines():
        if "dense<" in line:
            out.append(line[: line.index("dense<")] + "dense<...>")
        else:
            out.append(line)
    return "\n".join(out)


def _compile_linalg(model, x):
    import torch_mlir
    return torch_mlir.compile(model, (x,), output_type="linalg-on-tensors", use_make_fx=True)


# ── Level 1-2 ─────────────────────────────────────────────────────

def _marker_details(model, x) -> dict:
    """마커 분류별 상세 내역 (카테고리별 op와 사유)"""
    from torch_mlir.ir import Context, Module
    from rngd_pipeline.e2e_pipeline import mark_remaining, rewrite_to_rngd
    module = Module.parse(str(_compile_linalg(model, x)), Context())
    rewrite_to_rngd(module)
    return mark_remaining(module)


def run_level12(scale: str = DEFAULT_SCALE) -> dict:
    """IR 변환 정합성 검증 (Level 1-2)"""
    from rngd_pipeline.verify_transform import verify_transform

    sd = _scale(scale)
    model, x = build_base_model(scale)
    model_name = (f"LlamaDecoderLayer(dim={sd['dim']}, hidden={sd['hidden']}, n_heads={sd['n_heads']}, "
                  f"n_kv_heads={sd['n_kv_heads']}, GQA+RoPE{'+CausalMask' if sd.get('causal') else ''})")
    result = verify_transform(model, x, model_name, expect=LEVEL12_EXPECT)

    return {
        "model": result.model_name,
        "elapsed_s": result.elapsed_s,
        "ref_output_shape": result.ref_output_shape,
        "ref_output_dtype": result.ref_output_dtype,
        "ops_before": result.ops_before,
        "ops_after": result.ops_after,
        "rngd_count": result.rngd_count,
        "dataflow_nodes": result.dataflow_nodes,
        "dataflow_edges": result.dataflow_edges,
        "fusion": dict(result.fusion_groups),
        "pattern_templates": result.pattern_templates,
        "markers": result.marker_summary,
        "marker_samples": {k: [(name, reason) for name, reason in v[:3]]
                           for k, v in _marker_details(model, x).items()},
        "all_passed": result.all_passed,
        "pass_count": result.pass_count,
        "fail_count": result.fail_count,
        "checks": [
            {"name": c.name, "passed": c.passed, "expected": c.expected,
             "actual": c.actual, "detail": c.detail}
            for c in result.checks
        ],
    }


# ── Level 3 ───────────────────────────────────────────────────────

def _test_data(target: str) -> str:
    from rngd_pipeline import registry
    return (registry.load_judgment_targets().get(target) or {}).get("note") or ""


# 규모별 Decoder Layer 검증 (v0.10.0 실규모, v0.11.0 기본·중간 규모). 측정 이름과 커널은 exec_trace.DECODER_KERNELS.
_DECODER_DESC = {
    "sim_small": ("기본 규모 (dim=16, 헤드 1, RoPE)", "Decoder Layer (dim=16)", "Attention 패턴 (dim=16)", 600, 600),
    "sim_mid": ("중간 규모 GQA (dim=64, 헤드 8, KV 헤드 2, RoPE)", "Decoder Layer (dim=64)", "Attention 패턴 (dim=64)", 600, 600),
    "sim_full": ("Llama-3.1 8B 실스케일 (dim=4096, RoPE+CausalMask)", "Full Decoder Layer (dim=4096)",
                 "Attention 패턴 (dim=4096)", 900, 600),
}


def _run_level3_decoder(scale: str) -> dict:
    """Decoder Layer 전체와 Attention 패턴을 각각 실행 (세 규모 같은 구조, 판정은 레지스트리 기준).

    두 커널 모두 NPU 특화 IR 표시대로 실행하며(실행 기록 RNGD_EXEC), 실행 위치 대조는 run_all의
    attach_exec_trace가 한다. 기준 데이터: kernels/tools/gen_decoder_data.py --scale <규모>.
    """
    from rngd_pipeline.exec_trace import DECODER_KERNELS
    from rngd_pipeline.level3_judge import run_and_judge

    from rngd_pipeline import registry
    desc, block_label, attn_label, t_block, t_attn = _DECODER_DESC[scale]
    bt, at = DECODER_KERNELS[scale]["block"], DECODER_KERNELS[scale]["attn"]
    sd = _scale(scale)
    targets = registry.load_judgment_targets()
    # 최종 출력과 함께 층 안의 중간 출력 13곳도 판정한다 (2차 자체 점검 F-27). 하나라도 실패하면 모듈 실패.
    stage_targets = [t for t, info in targets.items()          # 레지스트리 순서 = 계산 순서
                     if info["kernel_bin"] == f"pilot_golden_{bt}" and t != bt]
    results, elapsed, output = run_and_judge(f"pilot_golden_{bt}", [bt, *stage_targets], timeout=t_block)
    if output == "TIMEOUT":
        return {"error": f"TIMEOUT ({t_block}s)", "profile": scale, "all_passed": False, "pass_count": 0, "total": 2}
    j = results[bt]
    stages = [{"target": t, "module": targets[t]["module"], "passed": results[t].passed,
               "rel_err_pct": results[t].rel_err_pct, "max_diff": results[t].max_diff,
               "n_compared": results[t].n_compared,
               "judgment": results[t].reason + (f" — 중간 출력 기준 데이터가 없습니다. kernels/tools/gen_decoder_data.py --scale {scale}로 "
                                                "만든 뒤 체크섬 목록을 갱신하세요" if "기대값 0개" in results[t].reason else "")}
              for t in stage_targets]
    stages_ok = all(s["passed"] for s in stages)

    def num(text, pattern, cast=float, default=-1):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else default

    def samples(text):
        return [{"idx": int(m.group(1)), "expected": float(m.group(2)), "actual": float(m.group(3)), "diff": float(m.group(4))}
                for m in re.finditer(r"\[(\d+)\] exp=([\-\d.]+) act=([\-\d.]+) diff=([\d.]+)", text)]

    def exec_lines(text):
        return "\n".join(l for l in text.splitlines() if l.startswith("RNGD_EXEC "))

    causal = bool(sd.get("causal"))
    scale_info = {
        "max_diff": j.max_diff if j.max_diff is not None else -1,
        "rel_err_pct": j.rel_err_pct if j.rel_err_pct is not None else -1,
        "ref_max": j.ref_max,
        "n_compared": j.n_compared,
        "gemm_count": num(output, r"총 GEMM: (\d+)회", int, 0),
        "kernel_launches": num(output, r"총 커널 실행: (\d+)회", int, 0),
        "elapsed_s": num(output, r"elapsed: ([\d.]+)s", float, 0) or elapsed,
        "samples": samples(output),
        "features": {"rope": True, "causal_mask": causal, "k_tiling": "K=1024", "m_kernel": "M=16"},
    }
    passed = j.passed and stages_ok
    failed_stages = [s["module"].split("· ")[-1] for s in stages if not s["passed"]]
    block = {
        "target": bt,
        "target_passed": j.passed,
        "module": block_label,
        "fusion": "FULL_DECODER",
        "e2e_bin": f"pilot_golden_{bt}",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "max_diff": scale_info["max_diff"],
        "rel_err_pct": j.rel_err_pct,
        "pytorch_shape": [1, sd["seq"], sd["dim"]],
        "detail": (f"GEMM {scale_info['gemm_count']}회·커널 실행 {scale_info['kernel_launches']}회, "
                   f"{'RoPE+CausalMask' if causal else 'RoPE'}, 전체 {j.n_compared or 0}개 원소 비교, "
                   f"중간 출력 {len(stages)}곳 {'모두 통과' if stages_ok else '실패: ' + ', '.join(failed_stages)}"),
        "judgment": j.reason + ("" if stages_ok else f" / 중간 출력 실패 {len(failed_stages)}곳: {', '.join(failed_stages)}"),
        "stages": stages,
        "criterion": {"family": j.family, "rel_tol": j.rel_tol, "ref_floor": j.ref_floor},
        "integrity": j.integrity,
        "test_data": _test_data(bt),
        "elapsed_s": scale_info["elapsed_s"],
        "data_injected": False,
        "exec_log": exec_lines(output),
    }

    # Attention 패턴 단위: 입력을 기준값에서 가져와 Attention만 실행
    ar, a_elapsed, a_out = run_and_judge(f"pilot_golden_{at}", [at, f"{at}_core"], timeout=t_attn)
    aj, ac = ar[at], ar[f"{at}_core"]
    a_pass = aj.passed and ac.passed
    a_gemm = num(a_out, r"총 GEMM: (\d+)회", int, 0)
    a_launch = num(a_out, r"총 커널 실행: (\d+)회", int, 0)
    attn = {
        "target": at,
        "target_passed": aj.passed,
        "module": attn_label,
        "fusion": "ATTENTION",
        "e2e_bin": f"pilot_golden_{at}",
        "passed": a_pass,
        "status": "PASS" if a_pass else "FAIL",
        "max_diff": aj.max_diff if aj.max_diff is not None else -1,
        "rel_err_pct": aj.rel_err_pct,
        "pytorch_shape": [1, sd["seq"], sd["dim"]],
        "detail": (f"QKV 프로젝션→RoPE→QKᵀ{'→마스크' if causal else ''}→Softmax→가중합→출력 프로젝션, GEMM {a_gemm}회·"
                   f"커널 실행 {a_launch}회, 전체 {aj.n_compared or 0}개 원소 비교"),
        "judgment": aj.reason + ("" if ac.passed else f" / 출력 프로젝션 전 실패: {ac.reason}"),
        "stages": [{"target": f"{at}_core", "module": targets[f"{at}_core"]["module"], "passed": ac.passed,
                    "rel_err_pct": ac.rel_err_pct, "max_diff": ac.max_diff, "n_compared": ac.n_compared,
                    "judgment": ac.reason}],
        "criterion": {"family": aj.family, "rel_tol": aj.rel_tol, "ref_floor": aj.ref_floor},
        "integrity": aj.integrity,
        "test_data": _test_data(at),
        "elapsed_s": num(a_out, r"elapsed: ([\d.]+)s", float, 0) or a_elapsed,
        "data_injected": False,
        "exec_log": exec_lines(a_out),
    }
    checks = [block, attn]
    return {
        "profile": scale,
        "profile_desc": desc,
        "all_passed": all(c["passed"] for c in checks),
        "pass_count": sum(1 for c in checks if c["passed"]),
        "total": len(checks),   # Decoder Layer, Attention 패턴
        "scale_info": scale_info,
        "checks": checks,
        "elapsed_s": round(scale_info["elapsed_s"] + attn["elapsed_s"], 2),
    }


def run_level3(scale: str = DEFAULT_SCALE) -> dict:
    """NPU 시뮬레이터 연산 정합성 검증 (Level 3). v0.11.0부터 세 규모 모두 Decoder Layer와 Attention 패턴을
    NPU 특화 IR 표시대로 실행한다."""
    return _run_level3_decoder(scale if scale in _DECODER_DESC else DEFAULT_SCALE)


def attach_exec_trace(level3: dict, rngd_ops: list[str] | None) -> None:
    """Level 3 모듈마다 실행 기록을 IR 표시와 대조해 붙인다 (v0.10.0, exec_trace).

    실행 기록이 필수인 커널(exec_trace.EXEC_TRACE_REQUIRED)은 기록이 없거나 어긋나면 그 모듈을 실패로 바꾼다.
    """
    from rngd_pipeline import exec_trace
    checks = level3.get("checks") or []
    for c in checks:
        log = c.pop("exec_log", "") or ""
        if c.get("e2e_bin") in (None, "N/A"):
            continue
        ev = exec_trace.evaluate(c["e2e_bin"], log, rngd_ops)
        c["exec_trace"] = ev
        if ev["required"] and ev["status"] != "ok" and c.get("status") == "PASS":
            c["passed"], c["status"] = False, "FAIL"
            c["judgment"] = f"{c.get('judgment') or ''} / 실행 위치 대조 실패: {ev['reason']}"
    if checks:
        level3["pass_count"] = sum(1 for c in checks if c.get("status") == "PASS")
        level3["all_passed"] = all(c.get("status") == "PASS" for c in checks)
    if checks:
        # 패턴별 NPU 검증 (성능지표 항목 4의 근거, v0.10.0 실규모, v0.11.0 세 규모)
        level3["pattern_verification"] = exec_trace.pattern_verification(checks, rngd_ops)


# ── 스냅샷 비교 (선택) ─────────────────────────────────────────────

def _snapshot_comparison() -> dict | None:
    """정기 검증 스냅샷이 있는 환경에서만 직전 대비 변화를 비교합니다."""
    if not _SNAPSHOT_DIR:
        return None
    snapshots = sorted(Path(_SNAPSHOT_DIR).glob("verify_*.json"))
    if len(snapshots) < 2:
        return None
    curr = json.loads(snapshots[-1].read_text())
    prev = json.loads(snapshots[-2].read_text())
    prev_mods = {m["name"]: m for m in prev["level3"]["modules"]}
    diffs = []
    for m in curr["level3"]["modules"]:
        pm = prev_mods.get(m["name"])
        if pm and pm["max_diff"] >= 0 and m["max_diff"] >= 0:
            ratio = m["max_diff"] / max(pm["max_diff"], 1e-10)
            diffs.append({"name": m["name"], "prev": pm["max_diff"], "curr": m["max_diff"],
                          "ratio": round(ratio, 2), "ok": ratio <= 2.0})
    return {
        "prev_timestamp": prev["timestamp"], "curr_timestamp": curr["timestamp"],
        "l12_prev": prev["level12"]["pass_count"], "l12_curr": curr["level12"]["pass_count"],
        "modules": diffs, "all_ok": all(d["ok"] for d in diffs),
    }


# ── IR 미리보기 ───────────────────────────────────────────────────

def _ir_detail(scale: str):
    """IR 미리보기, rngd.* 연산 목록, 마커 상세. 실패하면 (None, None)."""
    try:
        from torch_mlir.ir import Context, Module
        from rngd_pipeline.e2e_pipeline import insert_optimization_markers, mark_remaining, rewrite_to_rngd

        sd = _scale(scale)
        # Level 1-2 검증(run_level12)과 같은 모델: 화면에 보이는 IR이 검증한 IR과 같아야 함
        model, x = build_base_model(scale)
        compiled = _compile_linalg(model, x)
        print(f"[all_verify] IR compile done for scale={scale}, dim={sd['dim']}")

        module = Module.parse(str(compiled), Context())
        linalg_ir = str(module)
        rewrite_to_rngd(module)
        insert_optimization_markers(module)
        rngd_ir = str(module)
        rngd_ops = [line.strip() for line in rngd_ir.split("\n") if "rngd." in line]
        report = mark_remaining(module)

        marker_details = {k: [{"name": n, "reason": r} for n, r in v] for k, v in report.items() if v}
        converted = len(report.get("CONVERTED", []))
        fallback = len(report.get("CPU_FALLBACK", [])) + len(report.get("UNKNOWN", []))
        ir_data = {
            "linalg_preview": "\n".join(
                line if "dense<" not in line
                else line[: line.index("dense<")] + "dense<...> (가중치 상수 생략)"
                for line in linalg_ir.split("\n")
            )[:3000],
            "linalg_lines": linalg_ir.count("\n"),
            "rngd_preview": rngd_ir[:2000],
            "rngd_ir_full": filter_dense_constants(rngd_ir),
            "linalg_ir_full": filter_dense_constants(linalg_ir),
            "rngd_lines": rngd_ir.count("\n"),
            "rngd_ops": rngd_ops,
            "rngd_count": len(rngd_ops),
            "coverage_pct": 100.0 if not fallback else round(converted / max(converted + fallback, 1) * 100, 1),
            "converted_count": converted,
            "markers_summary": {k: len(v) for k, v in report.items() if v},
        }
        return ir_data, marker_details
    except Exception:  # noqa: BLE001 — 미리보기 실패가 검증 결과를 막지 않도록
        return None, None


# ── 실행 이력 저장 ─────────────────────────────────────────────────

def _kernel_files(level3: dict) -> list[tuple[str, Path, dict]]:
    """검증에서 실제로 실행한 커널의 소스 파일 (Cargo.toml의 [[bin]] 경로 기준)과 공통 실행 함수"""
    import re as _re

    cargo = config.KERNEL_DIR / "Cargo.toml"
    bin_paths = dict(_re.findall(r'\[\[bin\]\]\s*name\s*=\s*"([^"]+)"\s*path\s*=\s*"([^"]+)"',
                                 cargo.read_text())) if cargo.is_file() else {}
    files = []
    for ch in (level3.get("checks") or []) if level3 else []:
        b = ch.get("e2e_bin")
        if b in bin_paths:
            files.append((ch.get("module", b), config.KERNEL_DIR / bin_paths[b], ch))
    if files:
        files.append(("공통 실행 함수 (llama_npu)", config.KERNEL_DIR / "src" / "llama_npu.rs", {}))
    return files


def _kernel_sources(level3: dict, scale: str = DEFAULT_SCALE) -> list[dict]:
    kernels = []
    for module_name, path, ch in _kernel_files(level3):
        if not path.is_file():
            continue
        kernels.append({"module_name": module_name, "source_code": path.read_text(encoding="utf-8"),
                        "max_diff": ch.get("max_diff", 0), "passed": ch.get("passed", True)})
    return kernels


def _save_run(level12: dict, level3: dict, ir_data: dict | None, scale: str = DEFAULT_SCALE) -> None:
    l12, l3, ir = level12 or {}, level3 or {}, ir_data or {}
    storage.save_run({
        "model_name": "Llama-3.1 8B (Decoder Layer)",
        "model_type": "preset",
        "model_arch": "Decoder-only (GQA+RoPE)",
        "model_params": "8B",
        "verify_scale": "furiosa-opt 0.10 (gemm M=16·K=1024, 원소 연산 2,048개 단위)",
        "core_ops": "Attention,Linear,Norm",
        "coverage_pct": ir.get("coverage_pct", 0),
        "converted_count": ir.get("rngd_count", 0),
        "total_count": ir.get("rngd_count", 0),
        "pass_l12": l12.get("pass_count", 0),
        "total_l12": len(l12.get("checks", [])),
        "pass_l3": l3.get("pass_count", 0),
        "total_l3": l3.get("total", 0),
        "fusion": ir.get("fusion", {}),
        "markers": ir.get("markers_summary", l12.get("markers", {})),
        "rngd_ir": ir.get("rngd_ir_full", ir.get("rngd_preview", "")),
        "linalg_ir": ir.get("linalg_ir_full", ir.get("linalg_preview", "")),
        "kernels": _kernel_sources(level3, scale),
    })


# ── 캐시 ──────────────────────────────────────────────────────────

def _cache_path(scale: str) -> Path:
    if scale not in SCALES:
        raise ValueError(f"알 수 없는 검증 규모: {scale}")
    return config.CACHE_DIR / f"verify_{scale}.json"


def save_cache(scale: str, data: dict) -> None:
    try:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        data["_cached_at"] = datetime.now().isoformat()
        _cache_path(scale).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def load_cache(scale: str) -> dict | None:
    try:
        path = _cache_path(scale)
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    return None


# ── 통합 실행 ─────────────────────────────────────────────────────

def run_all(scale: str = DEFAULT_SCALE) -> dict:
    """Level 1-2 → Level 3 → IR 미리보기 → 이력 저장 → 캐시"""
    level12 = run_level12(scale)
    level3 = run_level3(scale)
    ir_data, marker_details = _ir_detail(scale)
    attach_exec_trace(level3, (ir_data or {}).get("rngd_ops"))

    result = {
        "level12": level12,
        "level3": level3,
        "snapshot": _snapshot_comparison(),
        "ir_detail": ir_data,
        "marker_details": marker_details,
    }
    try:
        _save_run(level12, level3, ir_data, scale)
    except Exception as e:  # noqa: BLE001
        print(f"[all_verify DB 저장 실패] {e}")
    save_cache(scale, result)
    return result
