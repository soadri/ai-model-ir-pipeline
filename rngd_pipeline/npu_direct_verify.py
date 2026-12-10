"""
npu_direct_verify.py — IR 변환 + NPU 연산 정합성 직접 검증 프레임워크

파이프라인:
  PyTorch 모델 → IR 변환 (rewrite_to_rngd) → Fusion 식별
  → PyTorch 모듈 구성 확인(캡처) → 모듈별 커널을 시뮬레이터에서 실행 → 판정

v0.8.0 (2차 자체 점검 F-06·F-07·F-09·F-10 조치):
  - 커널은 사전 생성한 PyTorch 기준 데이터(data/, seed 42)를 쓰며, 실행 시 데이터를 주입하지 않는다.
    이전의 reference_data 주입 경로(furiosa-opt 0.6 이전 형식)는 실행되지 않는 코드라 삭제했다.
  - 판정은 level3_judge.run_and_judge 한 곳에서: 기준 데이터 체크섬 → 커널 실행 → 전체 원소 측정값
    → 레지스트리 허용 오차. 규모별 배율(v06_scale)과 커널 내부 판정은 없다.
  - 커널이 없는 모듈은 SKIP으로 표시하고 통과로 세지 않는다.

프로파일 기반 설계:
  검증 대상 모델의 shape/파라미터를 프로파일로 분리하여,
  furiosa-opt 시뮬레이터 검증 → 타일링 확장 → Llama-3.1 8B 실제 스케일까지
  프레임워크 수정 없이 확장 가능.
"""

import torch
import torch.nn as nn
import torch_mlir
import numpy as np
import subprocess
import re
import time
import json
from dataclasses import dataclass, field
from pathlib import Path
from collections import OrderedDict
from . import config

KERNEL_PROJECT = config.KERNEL_DIR


# ══════════════════════════════════════════════════════════════════
# 검증 프로파일 — 모델 파라미터 + 커널 매핑
# ══════════════════════════════════════════════════════════════════

VERIFY_PROFILES = {
    "sim_small": {
        "desc": "furiosa-opt 시뮬레이터 검증 — gemm M=512,K=64,N=512 현실적 규모",
        "dim": 16, "hidden": 8, "n_heads": 1, "n_kv_heads": 1,
        "head_dim": 16, "seq_len": 8, "rms_eps": 1e-5,
        "kernels": {
            "ffn":     {"bin": "pilot_golden_ffn_e2e",     "ref": "reference_data_golden_ffn_e2e.rs"},
            "rmsnorm": {"bin": "pilot_golden_rmsnorm_e2e", "ref": "reference_data_golden_rmsnorm_e2e.rs"},
            "attn":    {"bin": "pilot_golden_attn_e2e",    "ref": "reference_data_golden_attn_e2e.rs"},
            "block":   {"bin": "pilot_golden_block_e2e",   "ref": "reference_data_golden_block_e2e.rs"},
        },
    },
    "sim_mid": {
        "desc": "중간 스케일 — Llama-3.1 8B GQA 구조 (dim=64, n_heads=8, n_kv_heads=2)",
        "dim": 64, "hidden": 128, "n_heads": 8, "n_kv_heads": 2,
        "head_dim": 8, "seq_len": 8, "rms_eps": 1e-5,
        "kernels": {
            "ffn":     {"bin": "pilot_golden_ffn_dim64",     "ref": "reference_data_ffn_dim64.rs"},
            "rmsnorm": {"bin": "pilot_golden_rmsnorm_dim64", "ref": "reference_data_rmsnorm_dim64.rs"},
            "attn":    {"bin": "pilot_golden_attn_dim64",    "ref": "reference_data_attn_dim64.rs"},
            "block":   {"bin": "pilot_golden_block_dim64",  "ref": "reference_data_block_dim64.rs"},
        },
    },
    "llama_8b": {
        "desc": "Llama-3.1 8B 실제 스케일 — 타일링 필요",
        "dim": 4096, "hidden": 14336, "n_heads": 32, "n_kv_heads": 8,
        "head_dim": 128, "seq_len": 128, "rms_eps": 1e-5,
        "kernels": {
            "ffn":     None,
            "rmsnorm": None,
            "attn":    None,
            "block":   None,
        },
    },
    "sim_full": {
        "desc": "Llama-3.1 8B 실스케일 (dim=4096, hidden=14336, RoPE+CausalMask)",
        "dim": 4096, "hidden": 14336, "n_heads": 32, "n_kv_heads": 8,
        "head_dim": 128, "seq_len": 8, "rms_eps": 1e-5, "causal": True,
        "kernels": {
            "ffn":     None,
            "rmsnorm": None,
            "attn":    None,
            "block":   {"bin": "pilot_golden_block_dim4096f", "ref": "reference_data_block_dim4096f.rs"},
        }
    },

}


# ══════════════════════════════════════════════════════════════════
# 모델 정의 — Llama Decoder Layer (모든 프로파일에서 동일 구조)
# ══════════════════════════════════════════════════════════════════

from .models import (LlamaDecoderLayer, LlamaRotaryEmbedding,
    LlamaAttention, LlamaRMSNorm, LlamaMLP,
    rotate_half, apply_rotary_pos_emb, create_model_from_profile)


# ══════════════════════════════════════════════════════════════════
# Phase A — IR 변환 + Fusion 식별
# ══════════════════════════════════════════════════════════════════

@dataclass
class IRTransformResult:
    """IR 변환 결과"""
    rngd_count: int
    fusion_groups: dict     # {name: count}
    coverage_pct: float
    ir_text: str


def run_ir_transform(model, x):
    """모델의 IR 변환 실행"""
    from torch_mlir.ir import Context, Module
    from .e2e_pipeline import rewrite_to_rngd, extract_dataflow, detect_fusion_patterns, mark_remaining
    from collections import Counter

    compiled = torch_mlir.compile(model, (x,), output_type="linalg-on-tensors", use_make_fx=True)
    ir_text = str(compiled)
    ctx = Context()
    module = Module.parse(ir_text, ctx)
    specs, _, _ = rewrite_to_rngd(module)
    nodes = extract_dataflow(module)
    groups = detect_fusion_patterns(nodes)
    report = mark_remaining(module)

    from .e2e_pipeline import conversion_coverage
    coverage, _, _ = conversion_coverage(report)

    return IRTransformResult(
        rngd_count=len(specs),
        fusion_groups=dict(Counter(g.name for g in groups)),
        coverage_pct=round(coverage, 1),
        ir_text=str(module),
    )


# ══════════════════════════════════════════════════════════════════
# Phase B — PyTorch 중간값 캡처
# ══════════════════════════════════════════════════════════════════

@dataclass
class ModuleCapture:
    """모듈별 캡처된 중간값"""
    name: str
    module_type: str
    input_data: torch.Tensor
    output_data: torch.Tensor
    weights: dict = field(default_factory=dict)  # 가중치도 캡처


def capture_model_data(model, x):
    """PyTorch 모델 실행 + 모듈별 중간값/가중치 캡처"""
    captures = OrderedDict()
    hooks = []

    def make_hook(name):
        def hook_fn(module, input, output):
            inp = input[0] if isinstance(input, tuple) else input
            out = output[0] if isinstance(output, tuple) else output
            if not isinstance(inp, torch.Tensor) or not isinstance(out, torch.Tensor):
                return
            weights = {}
            for pname, param in module.named_parameters():
                weights[pname] = param.data.detach().clone()
            captures[name] = ModuleCapture(
                name=name,
                module_type=type(module).__name__,
                input_data=inp.detach().clone(),
                output_data=out.detach().clone(),
                weights=weights,
            )
        return hook_fn

    for name, module in model.named_modules():
        if name and name.count('.') <= 1:
            hooks.append(module.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        final_output = model(x)

    for h in hooks:
        h.remove()

    # 전체 입출력
    captures['_input'] = ModuleCapture('_input', 'input', x.clone(), x.clone())
    captures['_output'] = ModuleCapture('_output', 'output', final_output.clone(), final_output.clone())

    return captures, final_output


# ══════════════════════════════════════════════════════════════════
# Phase C — Rust reference_data 생성 + 시뮬레이터 실행
# ══════════════════════════════════════════════════════════════════

@dataclass
class DirectVerifyResult:
    """모듈별 직접 검증 결과"""
    module_name: str
    fusion_group: str
    e2e_bin: str
    pytorch_output_shape: list
    max_diff: float
    passed: bool
    detail: str
    elapsed_s: float
    data_injected: bool     # 실행 시 데이터 주입 여부 (v0.8.0부터 기본 모델 경로는 항상 False)
    rel_err_pct: float | None = None   # 최대 오차 / 기준 출력 최대 절댓값 (%), 전체 원소 기준
    judgment: str | None = None        # 판정 근거 문장 (tolerance_policy)
    status: str = "PASS"               # PASS | FAIL | SKIP
    data_source: str = ""              # 기준 데이터 설명
    criterion: dict | None = None      # 판정 기준 {family, rel_tol, ref_floor}
    integrity: dict | None = None      # 기준 데이터 체크섬 확인 결과
    n_compared: int | None = None      # 비교한 원소 수
    test_data: str = ""                # 시험 데이터 형태 (레지스트리 judgment_targets.note)
    exec_log: str = ""                 # 커널의 실행 기록 줄(RNGD_EXEC), IR 표시와의 대조는 exec_trace (v0.10.0)


# (프로파일 커널 키, 표시 이름, fusion 그룹, 캡처 이름, 연산 체인)
_MODULES = [
    ("rmsnorm", "RMSNorm", "RMSNORM", "input_layernorm", "pow2→reduce→rsqrt→mul"),
    ("ffn", "FFN (SwiGLU)", "FFN", "mlp", "gate→SiLU→up→gate·up→down"),
    ("attn", "Attention", "ATTENTION", "self_attn", "QKV proj→score→softmax→AV→O_proj"),
    ("block", "Full Block", "FULL_BLOCK", None, "RMSNorm→Attn→+res→RMSNorm→FFN→+res"),
]
_DATA_SOURCE = "커널 기준 데이터 (사전 생성한 PyTorch 계산값, seed 42, data/SHA256SUMS로 확인)"


def verify_module(key, label, fusion, chain, profile, out_shape) -> DirectVerifyResult:
    """프로파일의 커널 하나를 실행하고 판정한다."""
    from .level3_judge import run_and_judge
    cfg = profile["kernels"].get(key)
    if not cfg:
        return DirectVerifyResult(
            module_name=label, fusion_group=fusion, e2e_bin="N/A", pytorch_output_shape=out_shape,
            max_diff=-1, passed=False, status="SKIP", elapsed_s=0, data_injected=False,
            detail=f"{chain}. 이 규모의 커널 없음 — 검증하지 않음 (통과로 세지 않음)",
            judgment="SKIP: 커널 없음",
        )
    bin_name = cfg["bin"]
    target = bin_name.removeprefix("pilot_golden_")
    results, elapsed, log = run_and_judge(bin_name, [target], timeout=cfg.get("timeout"))
    j = results[target]
    from . import registry
    test_data = (registry.load_judgment_targets().get(target) or {}).get("note") or ""
    return DirectVerifyResult(
        module_name=label, fusion_group=fusion, e2e_bin=bin_name, pytorch_output_shape=out_shape,
        max_diff=j.max_diff if j.max_diff is not None else -1, passed=j.passed, status=j.status,
        detail=f"{chain}. 전체 {j.n_compared or 0}개 원소 비교", elapsed_s=elapsed, data_injected=False,
        rel_err_pct=j.rel_err_pct, judgment=j.reason, data_source=_DATA_SOURCE,
        criterion={"family": j.family, "rel_tol": j.rel_tol, "ref_floor": j.ref_floor},
        integrity=j.integrity, n_compared=j.n_compared, test_data=test_data,
        exec_log="\n".join(l for l in (log or "").splitlines() if l.startswith("RNGD_EXEC ")),
    )


# ══════════════════════════════════════════════════════════════════
# Phase D — 전체 파이프라인 실행 + 리포트
# ══════════════════════════════════════════════════════════════════

@dataclass
class FullVerifyReport:
    """전체 정합성 검증 보고서"""
    profile_name: str
    profile_desc: str
    ir_result: IRTransformResult
    module_results: list       # list[DirectVerifyResult]
    captures_info: list        # 캡처된 모듈 정보
    total_elapsed_s: float

    @property
    def all_passed(self):
        # SKIP이 하나라도 있으면 전체 통과가 아님 (F-07)
        return bool(self.module_results) and all(r.status == "PASS" for r in self.module_results)

    @property
    def pass_count(self):
        return sum(1 for r in self.module_results if r.status == "PASS")

    @property
    def skip_count(self):
        return sum(1 for r in self.module_results if r.status == "SKIP")


def run_full_verify(profile_name="sim_small"):
    """전체 정합성 검증 파이프라인 실행"""
    profile = VERIFY_PROFILES[profile_name]
    print(f"\n{'='*60}")
    print(f"=== 직접 정합성 검증: {profile_name} ===")
    print(f"    {profile['desc']}")
    print(f"    dim={profile['dim']}, hidden={profile['hidden']}, n_heads={profile['n_heads']}, n_kv_heads={profile['n_kv_heads']}")
    print(f"{'='*60}")

    t0 = time.time()

    # 재현성을 위한 시드 고정 — 동일 시드 = 동일 가중치 + 동일 입력 = 동일 결과
    torch.manual_seed(42)

    # Phase A: IR 변환
    print(f"\n[Phase A] IR 변환...")
    model = LlamaDecoderLayer(
        profile["dim"], profile["hidden"], profile["n_heads"],
        profile["n_kv_heads"], profile["head_dim"],
        profile["seq_len"], profile["rms_eps"], causal=profile.get("causal", False),
    )
    model.eval()
    x = torch.randn(1, profile["seq_len"], profile["dim"])
    ir_result = run_ir_transform(model, x)
    print(f"  rngd.* op: {ir_result.rngd_count}개, 커버리지: {ir_result.coverage_pct}%")
    print(f"  Fusion: {ir_result.fusion_groups}")

    # Phase B: 데이터 캡처
    print(f"\n[Phase B] PyTorch 모듈별 데이터 캡처...")
    captures, pytorch_final = capture_model_data(model, x)
    captures_info = []
    for name, cap in captures.items():
        if name.startswith('_'):
            continue
        captures_info.append({
            "name": name,
            "type": cap.module_type,
            "input_shape": list(cap.input_data.shape),
            "output_shape": list(cap.output_data.shape),
            "n_weights": len(cap.weights),
        })
        print(f"  {name:35s} {cap.module_type:20s} {list(cap.input_data.shape)} → {list(cap.output_data.shape)} (가중치 {len(cap.weights)}개)")

    # Phase C-D: 모듈별 커널 실행과 판정
    # RMSNorm은 input_layernorm·post_attention_layernorm이 같은 커널·같은 기준 데이터를 쓰므로 한 번만 실행
    print(f"\n[Phase C-D] NPU 시뮬레이터 검증...")
    results = []
    for key, label, fusion, cap_name, chain in _MODULES:
        cap = captures.get(cap_name) if cap_name else None
        shape = list(cap.output_data.shape) if cap is not None else list(pytorch_final.shape)
        print(f"  {label}...")
        results.append(verify_module(key, label, fusion, chain, profile, shape))

    total_elapsed = round(time.time() - t0, 1)

    report = FullVerifyReport(
        profile_name=profile_name,
        profile_desc=profile["desc"],
        ir_result=ir_result,
        module_results=results,
        captures_info=captures_info,
        total_elapsed_s=total_elapsed,
    )

    return report


def print_full_report(report):
    """전체 보고서 출력"""
    print(f"\n{'='*60}")
    print(f"=== 직접 정합성 검증 보고서 ===")
    print(f"    프로파일: {report.profile_name} — {report.profile_desc}")
    print(f"    ⚠️ 검증 범위: {report.profile_name} 프로파일 한정. 다른 스케일은 해당 프로파일의 커널 구현 후 검증 필요.")
    print(f"    소요시간: {report.total_elapsed_s}s")
    print(f"{'='*60}")

    print(f"\n  Phase A — IR 변환:")
    print(f"    rngd.* op: {report.ir_result.rngd_count}개")
    print(f"    커버리지: {report.ir_result.coverage_pct}%")
    print(f"    Fusion: {report.ir_result.fusion_groups}")

    print(f"\n  Phase B — 캡처된 모듈: {len(report.captures_info)}개")

    print(f"\n  Phase C-D — NPU 직접 검증:")
    for r in report.module_results:
        icon = {"PASS": "✅", "SKIP": "⏭"}.get(r.status, "❌")
        print(f"\n    {icon} {r.module_name} [{r.fusion_group}] {r.status}")
        print(f"       커널: {r.e2e_bin} ({r.elapsed_s}s)")
        print(f"       판정: {r.judgment}")
        if r.test_data:
            print(f"       시험 데이터: {r.test_data}")
        print(f"       {r.detail}")

    print(f"\n{'='*60}")
    if report.all_passed:
        print(f"  ✅ 전체 PASS ({report.pass_count}/{len(report.module_results)})")
    else:
        failed = [f"{r.module_name}({r.status})" for r in report.module_results if r.status != "PASS"]
        print(f"  ❌ 전체 통과 아님: {failed}")

    # 프로파일 확장 안내
    unavailable = [name for name, cfg in VERIFY_PROFILES[report.profile_name]["kernels"].items()
                   if cfg is None]
    if unavailable:
        print(f"\n  ⚠️ 미지원 모듈 (타일링 커널 필요): {unavailable}")

    print(f"{'='*60}")


if __name__ == "__main__":
    # 사용 가능한 프로파일 표시
    print("=== 검증 프로파일 ===")
    for name, p in VERIFY_PROFILES.items():
        available = sum(1 for v in p["kernels"].values() if v is not None)
        total = len(p["kernels"])
        print(f"  {name:12s} dim={p['dim']:>5d} hidden={p['hidden']:>5d} 커널 {available}/{total} — {p['desc']}")

    # sim_small 프로파일로 직접 검증
    report = run_full_verify("sim_small")
    print_full_report(report)

    # sim_mid는 커널 없으므로 IR 변환만 확인
    print(f"\n\n{'='*60}")
    print("=== sim_mid 프로파일 (IR 변환만, NPU 커널 없음) ===")
    model_mid = LlamaDecoderLayer(64, 128, 8, 2, 8, 8, 1e-5)
    model_mid.eval()
    x_mid = torch.randn(1, 8, 64)
    ir_mid = run_ir_transform(model_mid, x_mid)
    print(f"  rngd.* op: {ir_mid.rngd_count}개, 커버리지: {ir_mid.coverage_pct}%")
    print(f"  Fusion: {ir_mid.fusion_groups}")
    print(f"  → NPU 검증: 타일링 커널 구현 후 VERIFY_PROFILES['sim_mid']['kernels'] 설정으로 활성화")
