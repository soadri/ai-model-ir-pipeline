"""
명령줄 실행 — 웹 화면 없이 변환과 검증을 바로 실행합니다.

    python -m server.cli info
    python -m server.cli verify [--scale sim_small|sim_mid] [--json result.json]
    python -m server.cli convert my_model.py [--json result.json]

Docker 이미지에서:
    docker run --rm ai-model-ir-pipeline:dev python -m server.cli verify --scale sim_mid
"""
import argparse
import json
import sys
import time
from pathlib import Path

from rngd_pipeline import __version__, config
from rngd_pipeline.kernel_backend import backend_info


def _mark(ok) -> str:
    return "통과" if ok else "실패"


def _templates_lines(t) -> list[str]:
    """예시 기반 패턴 식별 결과 (규칙 기반과의 비교)"""
    if not t:
        return []
    if t.get("error"):
        return [f"예시 기반 식별      실행하지 못함 ({t['error']})"]
    c = t.get("comparison", {})
    line = f"예시 기반 식별      규칙 기반과 {c.get('agree', 0)}/{c.get('total', 0)} 일치"
    if c.get("rule_only"):
        line += f" (템플릿 없음: {', '.join(c['rule_only'])})"
    out = [line]
    out += [f"   규칙 기반만 찾음: {m['pattern']} 노드 {m['nodes']}" for m in c.get("missed", [])]
    out += [f"   예시 기반만 찾음: {x['pattern']} 노드 {x['nodes']}" for x in c.get("extra", [])]
    return out


def _save(result: dict, path: str | None) -> None:
    if path:
        Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"\n전체 결과를 저장했습니다: {path}")


def cmd_info(_args) -> int:
    print(json.dumps({"version": __version__, "kernel": backend_info(),
                      "scales": config.AVAILABLE_SCALES}, ensure_ascii=False, indent=2))
    return 0


def cmd_verify(args) -> int:
    from server.services import preset_verify

    if args.scale not in config.AVAILABLE_SCALES:
        print(f"사용할 수 없는 검증 규모입니다: {args.scale} (사용 가능: {', '.join(config.AVAILABLE_SCALES)})")
        return 2
    config.ensure_dirs()
    print(f"Llama-3.1 8B Decoder Layer 구조, 검증 규모 {args.scale} — 변환과 3단계 검증을 시작합니다.\n")
    started = time.time()
    result = preset_verify.run_all(scale=args.scale)

    l12, l3, ir = result.get("level12") or {}, result.get("level3") or {}, result.get("ir_detail") or {}
    print("\n" + "=" * 60)
    print(f"NPU dialect 연산    {ir.get('rngd_count', '-')}개, 변환 커버리지 {ir.get('coverage_pct', '-')}%")
    print(f"복합 패턴           {l12.get('fusion') or '없음'}")
    for line in _templates_lines(l12.get("pattern_templates")):
        print(line)
    print(f"Level 1-2 IR 정합성  {l12.get('pass_count')}/{len(l12.get('checks', []))} {_mark(l12.get('all_passed'))}")
    for c in l12.get("checks", []):
        if not c.get("passed"):
            print(f"   실패: {c['name']} — {c.get('detail', '')}")
    print(f"Level 3 NPU 시뮬레이터 {l3.get('pass_count')}/{l3.get('total')} {_mark(l3.get('all_passed'))}")
    for c in l3.get("checks", []):
        status = c.get("status") or ("PASS" if c.get("passed") else "FAIL")
        mark = {"PASS": "✓", "SKIP": "–"}.get(status, "✗")
        print(f"   {mark} {c['module']:<34} {status:4s} {c.get('judgment') or ''}")
        if c.get("test_data"):
            print(f"     {'':<34} 시험 데이터: {c['test_data']}")
    print("=" * 60 + f"\n소요 시간 {time.time() - started:.1f}초")
    _save(result, args.json)
    return 0 if l12.get("all_passed") and l3.get("all_passed") else 1


def cmd_convert(args) -> int:
    from server.services import custom_convert

    code = Path(args.model_file).read_text(encoding="utf-8")
    config.ensure_dirs()
    started = time.time()
    try:
        model, x = custom_convert.prepare(code)
    except custom_convert.InputError as e:
        print(f"입력 오류: {e}")
        return 2
    result = custom_convert.analyze(model, x, code, started)

    l12, l3 = result.get("level12") or {}, result.get("level3") or {}
    summary = l3.get("summary", {}) if isinstance(l3, dict) else {}
    print("=" * 60)
    print(f"변환 커버리지       {result['coverage_pct']}% (변환 {result['converted_count']}개, "
          f"미지원 {result['unsupported_count']}개)")
    for u in result.get("unsupported", []):
        print(f"   미지원: {u.get('label') or u.get('name')} — {u['reason']}")
    print(f"복합 패턴           {result.get('fusion') or '없음'}")
    for line in _templates_lines(result.get("pattern_templates")):
        print(line)
    print(f"Level 1-2 수치 비교  {_mark(l12.get('passed'))} (상대 오차 {l12.get('rel_err_pct')}%)")
    l25 = l12.get("level25") or {}
    print(f"  Level 2.5 NPU 특화 IR 수치 의미  {_mark(l25.get('passed'))} ({l25.get('actual', '실행 안 됨')})")
    print(f"Level 3 NPU 시뮬레이터 {summary.get('status', '-')}: 레이어 {summary.get('total', summary.get('tested', 0))}개 중 "
          f"{summary.get('tested', 0)}개 시험, {summary.get('passed', 0)}개 통과, 검증 안 됨 {summary.get('skipped', 0)}개")
    for r in (l3.get("results") or []) if isinstance(l3, dict) else []:
        npu = r.get("npu_result")
        if not npu:
            print(f"   검증 안 됨: {r.get('layer')} — {r.get('reason', '')}")
        elif not npu.get("passed"):
            print(f"   실패: {r.get('layer')} — {npu.get('detail') or npu.get('judgments')}")
    print("=" * 60 + f"\n소요 시간 {result['elapsed_s']}초")
    _save(result, args.json)
    if getattr(args, "require_pass", False):
        # 「전체 통과」만 인정: 시험하지 못한 레이어가 있으면(부분 검증) 실패 (2차 자체 점검 F-19)
        if not (l12.get("passed") and summary.get("status") == "전체 통과"):
            print(f"검증을 모두 통과하지 못했습니다 (--require-pass, Level 3 {summary.get('status', '-')}).")
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m server.cli", description="AI 모델 변환(표준 IR) 파이프라인")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="버전과 실행 환경")
    v = sub.add_parser("verify", help="기본 모델(Llama-3.1 8B Decoder Layer) 변환과 3단계 검증")
    v.add_argument("--scale", default="sim_small")
    v.add_argument("--json", help="전체 결과를 저장할 파일")
    c = sub.add_parser("convert", help="사용자 정의 모델 파일 변환과 검증 (model, x 변수 필요)")
    c.add_argument("model_file")
    c.add_argument("--json", help="전체 결과를 저장할 파일")
    c.add_argument("--require-pass", action="store_true",
                   help="Level 1-2 통과와 Level 3 「전체 통과」(모든 레이어 시험·통과)가 아니면 종료 코드 1 (CI·Release용)")
    args = ap.parse_args()
    return {"info": cmd_info, "verify": cmd_verify, "convert": cmd_convert}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
