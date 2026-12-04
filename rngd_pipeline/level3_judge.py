"""
level3_judge.py — Level 3 커널 실행과 판정을 한 번에 (v0.8.0)

기본 모델(규모별), 실규모, 사용자 모델 경로가 모두 이 함수 하나로 커널을 실행하고 판정한다.
순서: 기준 데이터 체크섬 확인 → 커널 실행 → 측정값 읽기 → 레지스트리 기준으로 판정.
판정 규칙은 tolerance_policy, 체크섬은 data_integrity에 있다.
"""
from __future__ import annotations

import time

from . import data_integrity, registry
from .tolerance_policy import Judgment, judge, judge_kernel_output


def run_and_judge(bin_name: str, targets: list[str], timeout: int | None = None,
                  inputs: dict[str, bytes] | None = None) -> tuple[dict[str, Judgment], float, str]:
    """커널 bin 하나를 실행하고 그 안의 측정 대상(targets)을 각각 판정한다.

    Returns: ({target: Judgment}, 실행 시간(초), 커널 로그)
    """
    from .kernel_backend import run_kernel

    known = registry.load_judgment_targets()
    out: dict[str, Judgment] = {}
    for t in targets:
        info = known.get(t)
        if info is None or info["kernel_bin"] != bin_name:
            j = judge(t, None)
            j.reason = (f"판정 기준 없음: 레지스트리에 '{t}'가 없음" if info is None
                        else f"레지스트리 불일치: '{t}'의 커널은 {info['kernel_bin']} (실행 요청 {bin_name})")
            out[t] = j
    if out:
        return out, 0.0, ""

    globs = sorted({g for t in targets for g in known[t]["data_globs"]})
    integrity = data_integrity.verify(globs) if globs else None
    if integrity is not None and not integrity["ok"]:
        return {t: judge_kernel_output(t, False, "", integrity) for t in targets}, 0.0, ""

    t0 = time.time()
    ok, log, _stats = run_kernel(bin_name, timeout, inputs=inputs)
    elapsed = round(time.time() - t0, 2)
    return {t: judge_kernel_output(t, ok, log, integrity) for t in targets}, elapsed, log
