#!/usr/bin/env python3
"""CLI 검증 결과(JSON)를 GitHub Actions 요약(마크다운)으로 정리합니다.

사용법: verify_summary.py <결과.json> <제목>   → 표준 출력으로 마크다운
"""
import json
import sys


def mark(ok):
    return "✅" if ok else "❌"


def main():
    path, title = sys.argv[1], sys.argv[2]
    d = json.load(open(path, encoding="utf-8"))
    l12, l3, ir = d.get("level12") or {}, d.get("level3") or {}, d.get("ir_detail") or {}
    out = [f"### {title}", "",
           "| 항목 | 결과 |", "|:--|:--|",
           f"| 변환 커버리지 | {ir.get('coverage_pct', '–')}% |",
           f"| NPU dialect 연산 | {ir.get('rngd_count', '–')}개 |",
           f"| Level 1-2 IR 정합성 | {mark(l12.get('all_passed'))} {l12.get('pass_count')}/{len(l12.get('checks', []))} |",
           f"| Level 3 NPU 시뮬레이터 | {mark(l3.get('all_passed'))} {l3.get('pass_count')}/{l3.get('total')} |"]
    pv = l3.get("pattern_verification")
    if pv:
        out.append(f"| 패턴 단위 NPU 검증 | {mark(pv.get('verified') == pv.get('total'))} {pv.get('verified')}/{pv.get('total')} |")
    out += ["", "| Level 3 모듈 | 상대 오차 | 실행 위치 (IR 표시와 대조) | 판정 |", "|:--|--:|:--|:--:|"]
    for c in l3.get("checks", []):
        rel = c.get("rel_err_pct")
        # GitHub가 '#숫자'를 Issue 번호로 링크하지 않도록 '#'과 숫자 사이에 보이지 않는 문자를 넣음
        name = str(c.get('module') or '').replace('#', '#\u2060')
        et = c.get("exec_trace") or {}
        sm = (et.get("check") or {}).get("summary") or {}
        place = (f"{mark(et.get('status') == 'ok')} NPU {sm.get('npu', 0)} · 적재 시 배치 {sm.get('layout', 0)} · "
                 f"CPU 대체 {sm.get('cpu_fallback', 0)}" if sm else "기록 없음")
        out.append(f"| {name} | {f'{rel:.4g}%' if rel is not None else '–'} | {place} | {mark(c.get('passed'))} |")
    print("\n".join(out))
    ok = l12.get("all_passed") and l3.get("all_passed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
