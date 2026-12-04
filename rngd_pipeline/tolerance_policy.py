"""
tolerance_policy.py — Level 3 판정 (v0.8.0부터 판정은 이 모듈 한 곳에서만 한다)

2차 자체 점검(2026. 12.)의 F-06·F-10·F-11·F-14 조치로 판정 구조를 다음 원칙에 맞춰 다시 만들었다.

  단일 판정     커널은 통과·실패를 판정하지 않고 측정값(`RNGD_MEASURE {json}` 한 줄)만 출력한다.
                판정은 이 모듈의 judge()가 하고, 기준은 변환 규칙 레지스트리의 tolerance_families
                표에서만 읽는다(registry.load_tolerance_families). 코드에 허용 오차 상수를 두지 않는다.
  엄격한 쪽     통과 조건은 하나다: max_diff / max(ref_max, ref_floor) <= rel_tol.
                ref_floor는 기준 최대값이 0에 가까울 때만 작용하는 분모 하한이며, 절대·상대 중
                하나만 만족하면 통과하는 방식(OR)이나 규모별 배율(v06_scale 등)은 두지 않는다.
  실패 기본값   측정값이 없거나, 비교 원소 수가 기대값·실제값과 다르거나, NaN·Inf가 있거나,
                판정 기준을 찾지 못하거나, 기준 데이터 체크섬이 다르면 실패로 판정한다.
  판정 근거     결과마다 기준의 출처(계열, rel_tol, ref_floor)와 측정값을 함께 남긴다.

ref_max는 커널이 기대값(기준 데이터) 전체에서 계산한 최대 절댓값이다. 실제값이 틀려도 분모가
따라 커지지 않으며, 기대값 자체는 실행 전 체크섬으로 확인한다(data_integrity).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

MEASURE_RE = re.compile(r"^RNGD_MEASURE (\{.*\})\s*$", re.M)


@dataclass
class Judgment:
    target: str
    passed: bool
    status: str                     # PASS | FAIL | SKIP
    reason: str
    family: str | None = None
    rel_tol: float | None = None
    ref_floor: float | None = None
    max_diff: float | None = None
    ref_max: float | None = None
    rel_err_pct: float | None = None
    n_compared: int | None = None
    integrity: dict | None = None   # 기준 데이터 체크섬 확인 결과
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_measures(log: str) -> dict[str, dict]:
    """커널 출력에서 측정값 줄을 모두 읽는다. 같은 이름이 두 번 나오면 그 이름은 무효(None)로 둔다."""
    found: dict[str, dict | None] = {}
    for m in MEASURE_RE.finditer(log or ""):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = d.get("name")
        if not isinstance(name, str):
            continue
        found[name] = None if name in found else d
    return found


def criterion(target: str) -> tuple[dict | None, dict | None]:
    """측정 이름 → (판정 대상 정보, 계열 기준). 레지스트리에 없으면 None"""
    from . import registry
    t = registry.load_judgment_targets().get(target)
    if not t:
        return None, None
    return t, registry.load_tolerance_families().get(t["family"])


def judge(target: str, measure: dict | None) -> Judgment:
    """측정값 하나를 레지스트리 기준으로 판정한다 (실패 기본값)."""
    t, fam = criterion(target)
    if t is None or fam is None:
        return Judgment(target, False, "FAIL", f"판정 기준 없음: 레지스트리에 '{target}' 대상 또는 계열 기준이 없음")
    base = dict(family=t["family"], rel_tol=fam["rel_tol"], ref_floor=fam["ref_floor"])
    if not measure:
        return Judgment(target, False, "FAIL", "측정값 없음: 커널 출력에서 RNGD_MEASURE를 찾지 못함(또는 중복)", **base)
    try:
        n_e, n_a, n_c = int(measure["n_expected"]), int(measure["n_actual"]), int(measure["n_compared"])
        nonfinite = int(measure["nonfinite"])
        max_diff, ref_max = float(measure["max_diff"]), float(measure["ref_max"])
    except (KeyError, TypeError, ValueError) as e:
        return Judgment(target, False, "FAIL", f"측정값 형식 오류: {e}", **base)
    base.update(max_diff=max_diff, ref_max=ref_max, n_compared=n_c)
    if n_c == 0 or n_e != n_a or n_c != n_e:
        return Judgment(target, False, "FAIL",
                        f"비교 원소 수 불일치: 기대값 {n_e}개, 실제값 {n_a}개, 비교 {n_c}개", **base)
    if nonfinite:
        return Judgment(target, False, "FAIL", f"NaN·Inf {nonfinite}개", **base)
    if not (math.isfinite(max_diff) and math.isfinite(ref_max)):
        return Judgment(target, False, "FAIL", "측정값이 유한하지 않음", **base)

    rel_tol, floor = fam["rel_tol"], fam["ref_floor"]
    denom = max(abs(ref_max), floor)
    if denom == 0:
        rel = 0.0 if max_diff == 0 else math.inf
    else:
        rel = max_diff / denom
    passed = rel <= rel_tol
    rel_pct = round(rel * 100, 4) if math.isfinite(rel) else None
    floor_note = f" (분모 하한 {floor:g} 적용)" if abs(ref_max) < floor else ""
    if rel_tol == 0:
        reason = f"오차 {max_diff:.6g} {'= 0' if passed else '≠ 0'} (기준: 오차 0, {t['family']})"
    else:
        reason = (f"상대 오차 {rel * 100:.4g}% {'≤' if passed else '>'} {rel_tol * 100:g}% "
                  f"({t['family']}, 최대 오차 {max_diff:.6g} / 기준 최대값 {ref_max:.6g}{floor_note}, "
                  f"전체 {n_c}개 원소)")
    return Judgment(target, passed, "PASS" if passed else "FAIL", reason, rel_err_pct=rel_pct, **base)


def judge_kernel_output(target: str, kernel_ok: bool, log: str, integrity: dict | None = None) -> Judgment:
    """커널 실행 결과 전체를 판정한다: 체크섬 → 실행 성공 → 측정값 → 기준."""
    if integrity is not None and not integrity.get("ok", False):
        t, fam = criterion(target)
        j = Judgment(target, False, "FAIL", f"기준 데이터 확인 실패: {integrity.get('reason')}",
                     family=(t or {}).get("family"), integrity=integrity)
        return j
    if not kernel_ok:
        j = judge(target, None)
        j.passed, j.status = False, "FAIL"
        j.reason = "커널 실행 실패 (빌드·실행 오류 또는 시간 초과)"
        j.integrity = integrity
        return j
    j = judge(target, parse_measures(log).get(target))
    j.integrity = integrity
    return j


def describe_policy() -> list[dict]:
    """화면·문서용 판정 기준 목록"""
    from . import registry
    return [{"family": k, **v, "display": registry.format_tolerance(k)}
            for k, v in registry.load_tolerance_families().items()]


if __name__ == "__main__":
    for row in describe_policy():
        print(f"  {row['family']:12s} {row['display']:40s} {row['basis']}")
