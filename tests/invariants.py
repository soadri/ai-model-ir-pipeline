"""
판정 구조 불변식 시험 (v0.8.0, 2차 자체 점검 F-06 재발 방지) — PyTorch·시뮬레이터 없이 실행

    python tests/invariants.py

판정 기준이 한 곳(레지스트리)에만 있고, 문서와 같으며, 커널이 판정하지 않고, 판정 함수가 실패를
기본값으로 하는지 확인한다. v0.9.0부터 사용자 코드 컨테이너 격리 설정(F-20)도 확인한다. 하나라도 어기면 종료 코드 1로 끝나 CI가 실패한다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# 이 시험은 저장소 자체(공개판 기준 데이터, local 실행)를 대상으로 한다. 운영판처럼 RNGD_* 환경 변수가
# 설정된 셸에서 실행해도 결과가 같도록 저장소 기준으로 고정한다.
for _k in ("RNGD_KERNEL_BACKEND", "RNGD_DOCKER_CONTAINER"):
    os.environ.pop(_k, None)
os.environ["RNGD_KERNEL_DIR"] = str(ROOT / "kernels")
os.environ["RNGD_VAR_DIR"] = tempfile.mkdtemp(prefix="rngd-inv-")

from rngd_pipeline import config, data_integrity, registry  # noqa: E402
from rngd_pipeline.tolerance_policy import judge, judge_kernel_output, parse_measures  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, name: str, detail: str = "") -> None:
    print(f"  {'✓' if cond else '✗'} {name}" + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def code_only(path: Path) -> str:
    """주석과 docstring을 뺀 코드 (설명 문장에 나오는 옛 이름은 검사하지 않음)"""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            body[0] = ast.Pass()
    return ast.unparse(tree)


def measure(name, max_diff, ref_max, n=64, n_a=None, n_c=None, nonfinite=0):
    d = {"name": name, "n_expected": n, "n_actual": n if n_a is None else n_a,
         "n_compared": n if n_c is None else n_c, "nonfinite": nonfinite, "max_diff": max_diff, "ref_max": ref_max}
    return "RNGD_MEASURE " + json.dumps(d)


def main() -> int:
    registry.build_db(force=True)
    fams = registry.load_tolerance_families()
    targets = registry.load_judgment_targets()

    print("1. 기준은 레지스트리 한 곳: ops.tolerance 표시가 계열 기준과 같음 (M-12 회귀)")
    con = registry._con()
    rows = con.execute("SELECT op_name, family, tolerance FROM ops").fetchall()
    con.close()
    bad = [r["op_name"] for r in rows if r["family"] not in fams or r["tolerance"] != registry.format_tolerance(r["family"])]
    check(not bad, "변환 규칙 26개의 허용 오차 표시 = tolerance_families", f"불일치 {bad}")
    check(all(t["family"] in fams for t in targets.values()), "판정 대상의 계열 기준이 모두 있음")

    print("2. 레지스트리 기준 = 문서(docs/GUIDE.md) 기준, 문서보다 느슨할 수 없음")
    guide = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- tolerance-table.*?-->(.*?)<!-- /tolerance-table -->", guide, re.S)
    doc = {}
    for line in (m.group(1) if m else "").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] in fams:
            doc[cells[0]] = (float(cells[1].rstrip("%")) / 100, float(cells[2]))
    check(set(doc) == set(fams), "문서 표에 모든 계열이 있음", f"문서 {sorted(doc)}, 레지스트리 {sorted(fams)}")
    for fam, f in fams.items():
        if fam in doc:
            check((f["rel_tol"], f["ref_floor"]) == doc[fam], f"{fam}: 레지스트리 {f['rel_tol']:g}/{f['ref_floor']:g} = 문서 {doc[fam][0]:g}/{doc[fam][1]:g}")

    print("3. 커널은 판정하지 않음: 판정 대상 커널에 측정값 출력이 있고 판정 assert·허용 오차가 없음")
    src = ROOT / "kernels" / "src"
    by_bin: dict[str, list[str]] = {}
    for t, info in targets.items():
        by_bin.setdefault(info["kernel_bin"], []).append(t)
    # 규모 공통 실행 함수(llama_npu.rs의 run_block·run_attn)가 내는 측정 이름 (v0.11.0)
    ln_code = "\n".join(line.split("//")[0] for line in (src / "llama_npu.rs").read_text(encoding="utf-8").splitlines())
    scale_names = {n: (p, a) for n, p, a in re.findall(
        r'pub const (\w+): Scale = Scale \{.*?prefix: "([^"]+)", attn: "([^"]+)"', ln_code, re.S)}
    rb = ln_code[ln_code.index("pub async fn run_block"):ln_code.index("pub async fn run_attn")]
    block_stages = re.findall(r'report_measure\(&m\("(\w+)"\)', rb)
    check(len(scale_names) == 3 and len(block_stages) == 13, "공통 실행 함수: 규모 3개, 중간 출력 13곳",
          f"{sorted(scale_names)}, {block_stages}")
    for b, ts in sorted(by_bin.items()):
        text = (src / f"{b}.rs").read_text(encoding="utf-8")
        code = "\n".join(line.split("//")[0] for line in text.splitlines())
        emitted = set(re.findall(r'report_measure\("([^"]+)"', code))
        for m in re.finditer(r"run_block\(&mut ctx, &(\w+)\)", code):
            pre = scale_names[m.group(1)][0]
            emitted |= {pre} | {f"{pre}_{st}" for st in block_stages}
        for m in re.finditer(r"run_attn\(&mut ctx, &(\w+)\)", code):
            at = scale_names[m.group(1)][1]
            emitted |= {at, f"{at}_core"}
        missing = [t for t in ts if t not in emitted]
        asserts = re.findall(r"assert(?:_eq|_ne)?!\s*\(", code)
        check(not missing and not asserts, f"{b}", f"측정값 출력 없음 {missing}, assert {len(asserts)}개")
    tp = code_only(ROOT / "rngd_pipeline" / "tolerance_policy.py")
    check(not re.search(r"MODULE_TOLERANCE|SCALE_FACTOR|v06_scale|abs_tol", tp), "판정 함수에 허용 오차 상수·배율 없음")
    for f in ("custom_npu_verify.py",):
        t = code_only(ROOT / "rngd_pipeline" / f)
        check(not re.search(r"check_tolerance|v06_scale|max_diff\s*<\s*0\.0", t), f"{f}에 별도 판정 경로 없음")
    t = code_only(ROOT / "server" / "services" / "preset_verify.py")
    check("run_kernel(" not in t, "실규모 경로도 단일 판정 경로(run_and_judge) 사용")

    print("4. 판정 함수: 엄격한 쪽 우선, 실패 기본값 (F-06, M-09 회귀)")
    check(not judge("attn_dim64", parse_measures(measure("attn_dim64", 0.0511, 1.0))["attn_dim64"]).passed,
          "contraction 상대 5.11% → 실패 (절대 오차가 작아도)")
    check(judge("attn_dim64", parse_measures(measure("attn_dim64", 0.0499, 1.0))["attn_dim64"]).passed,
          "contraction 상대 4.99% → 통과")
    check(not judge("attn_dim64", parse_measures(measure("attn_dim64", 0.300049, 0.3496))["attn_dim64"]).passed,
          "M-07 +0.3 사례(상대 85.8%) → 실패")
    check(not judge("gelu", parse_measures(measure("gelu", 0.0011, 1.0))["gelu"]).passed, "elementwise 상대 0.11% → 실패")
    check(not judge("gelu", parse_measures(measure("gelu", 0.0087, 1.0))["gelu"]).passed,
          "M-05 입력 A 사례(GELU 상수 0.5→0.49, 상대 0.87%) → 실패 (F-31 회귀)")
    check(judge("gelu", parse_measures(measure("gelu", 1.1920929e-7, 1.0619164))["gelu"]).passed,
          "f32 커널 실측 오차(상대 1.1e-7) → 통과")
    check(judge("relu", parse_measures(measure("relu", 0.0, 0.0))["relu"]).passed, "기대값이 모두 0이고 오차 0 → 통과 (분모 하한)")
    check(not judge("relu", parse_measures(measure("relu", 1e-4, 0.0))["relu"]).passed, "기대값 0, 오차 1e-4 → 실패 (분모 하한 0.001의 0.1%)")
    check(not judge_kernel_output("block_dim64f", True, "max_diff=0.01 ref_max=1.0").passed, "측정값 줄 없음 → 실패")
    check(not judge_kernel_output("block_dim64f", True, measure("block_dim64f", 0.0, 1.0, n=64, n_c=8)).passed,
          "일부 원소만 비교(M-06c 유형) → 실패")
    check(not judge_kernel_output("block_dim64f", True, measure("block_dim64f", 0.0, 1.0, n=64, n_a=63)).passed, "원소 수 불일치 → 실패")
    check(not judge_kernel_output("block_dim64f", True, measure("block_dim64f", 0.0, 1.0, nonfinite=1)).passed, "NaN 포함 → 실패")
    check(not judge_kernel_output("block_dim64f", False, measure("block_dim64f", 0.0, 1.0)).passed, "커널 실행 실패 → 실패")
    dup = measure("block_dim64f", 0.0, 1.0) + "\n" + measure("block_dim64f", 0.0, 1.0)
    check(not judge_kernel_output("block_dim64f", True, dup).passed, "같은 측정값 두 번 → 실패")
    check(not judge_kernel_output("unknown_target", True, measure("unknown_target", 0.0, 1.0)).passed, "레지스트리에 없는 대상 → 실패")
    check(not judge_kernel_output("block_dim64f", True, measure("block_dim64f", 0.0, 1.0), {"ok": False, "reason": "x"}).passed,
          "체크섬 불일치 → 실행 결과와 관계없이 실패")

    print("5. 기준 데이터 체크섬 (F-18, M-07·M-08 회귀)")
    for t, info in sorted(targets.items()):
        if info["data_globs"] and info["data_globs"] != ["block_dim4096f_*.bin"]:   # 실규모 데이터(운영판)는 저장소에 없음
            r = data_integrity.verify(info["data_globs"])
            check(r["ok"], f"{t}: {r['reason']}")
    r = data_integrity.verify(targets["block_dim4096f"]["data_globs"])
    check(not r["ok"], "실규모 데이터가 체크섬 목록에 없으면 실패 (실패 기본값)")
    tmp = Path(tempfile.mkdtemp(prefix="rngd-data-"))
    try:
        shutil.copytree(config.KERNEL_DATA_DIR, tmp / "data")
        shutil.copytree(config.KERNEL_DIR / "src", tmp / "src")
        orig = config.KERNEL_DATA_DIR
        config.KERNEL_DATA_DIR = tmp / "data"
        f = tmp / "data" / "block_dim64f_stage_o.bin"
        b = bytearray(f.read_bytes()); b[0] ^= 0x01; f.write_bytes(bytes(b))
        check(not data_integrity.verify(targets["attn_dim64"]["data_globs"])["ok"], "기대값 1비트 변경 → 실패")
        f = tmp / "data" / "block_dim64f_q_proj_n0_t0.bin"
        f.write_bytes(bytes(len(f.read_bytes())))
        check(not data_integrity.verify(targets["block_dim64f"]["data_globs"])["ok"], "가중치 파일을 0으로 → 실패")
        (tmp / "data" / "block_dim16f_ffn_down_n0_t0.bin").unlink()
        check(not data_integrity.verify(targets["block_dim16f"]["data_globs"])["ok"], "기준 데이터 파일 삭제 → 실패")
        config.KERNEL_DATA_DIR = orig
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("6. 안내 이미지 태그 = 현재 MINOR 버전 (VERSIONING: MINOR가 바뀌면 안내 태그도 바꿈)")
    from rngd_pipeline import __version__
    minor = ".".join(__version__.split(".")[:2])
    for rel in ("README.md", "docs/GUIDE.md", "docs/BUILD.md", "examples/README.md", "docker-compose.yml", "site/index.html"):
        tags = set(re.findall(r"ai-model-ir-pipeline:(\d+\.\d+)\b", (ROOT / rel).read_text(encoding="utf-8")))
        check(tags == {minor}, f"{rel}: 이미지 태그 {sorted(tags) or '없음'} = {minor}")

    print("7. 사용자 코드 컨테이너 격리 (F-20): 격리 옵션, 호스트 폴더 연결 없음, 실패 기본값")
    from server.services import custom_convert as cc
    cmd = cc.sandbox_command("rngd-custom-test")
    joined = " ".join(cmd)
    for need in ("--rm", "--network none", "--cap-drop ALL", "--security-opt no-new-privileges", "--pids-limit", "--memory"):
        check(need in joined, f"격리 옵션 {need}")
    check(not any(a in ("-v", "--volume", "--mount", "--privileged") or a.startswith(("--volume=", "--mount=")) for a in cmd),
          "호스트 폴더 연결·특권 모드 없음")
    check(cmd[cmd.index("--network") + 1] == "none", "네트워크 없음")
    saved = {k: os.environ.get(k) for k in ("RNGD_CUSTOM_SANDBOX", "RNGD_DOCKER_BIN")}
    try:
        os.environ["RNGD_CUSTOM_SANDBOX"] = "docker"
        os.environ["RNGD_DOCKER_BIN"] = "/nonexistent/docker"
        r = cc.run_isolated("x = 1", timeout=10)
        check("error" in r and "실행하지 않았습니다" in r["error"], "docker를 시작할 수 없으면 실행하지 않고 오류 (다른 방식으로 대신 실행 안 함)")
        os.environ["RNGD_CUSTOM_SANDBOX"] = "contianer"
        r = cc.run_isolated("x = 1", timeout=10)
        check("error" in r and "실행하지 않았습니다" in r["error"], "격리 방식 값이 잘못되면 실행하지 않고 오류")
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    print("8. 실행 위치 대조 (v0.10.0): IR 표시와 검증 커널의 실제 실행 위치가 다르면 실패")
    from rngd_pipeline import exec_trace as et
    ir = [
        '%1 = "rngd.elementwise"(%0) {op = "pow2", rngd.fusion = "[rmsnorm_0]"} : (t) -> t',
        '%2 = "rngd.reduce"(%1) {op = "sum", rngd.exec = "cpu_fallback", rngd.exec_reason = "simulator-unsupported", rngd.fusion = "[rmsnorm_0]"} : (t) -> t',
        '%3 = "rngd.transpose"(%2) {perm = "[1, 0]", rngd.fusion = "[attention_0]"} : (t) -> t',
        '%4 = "rngd.batch_gemm"(%3, %3) {rngd.fusion = "[attention_0]"} : (t, t) -> t',
    ]
    ops = et.parse_ir_ops(ir)

    def rec(ops_, expect, place, kernel="k", launches=1):
        return "RNGD_EXEC " + json.dumps({"ops": ops_, "expect": expect, "place": place, "kernel": kernel,
                                          "launches": launches, "note": ""})

    good = "\n".join([rec([0], "elementwise.pow2", "npu"), rec([1], "reduce.sum", "cpu_fallback"),
                      rec([2], "transpose", "layout"), rec([3], "batch_gemm", "npu")])
    r = et.check(ops, et.parse_records(good))
    check(r.ok and r.summary["npu"] == 2 and r.summary["layout"] == 1, "표시대로 실행한 기록은 통과", str(r.issues))
    cases = {
        "NPU 표시 연산을 CPU에서 실행하면 실패": good.replace('"batch_gemm", "place": "npu"', '"batch_gemm", "place": "cpu"'),
        "NPU 표시 연산을 CPU 대체로 실행하면 실패": good.replace('"elementwise.pow2", "place": "npu"', '"elementwise.pow2", "place": "cpu_fallback"'),
        "CPU 대체 표시 연산을 NPU에서 실행하면 실패 (표시를 고쳐야 함)": good.replace('"reduce.sum", "place": "cpu_fallback"', '"reduce.sum", "place": "npu"'),
        "계산 연산을 데이터 배치로 처리하면 실패": good.replace('"batch_gemm", "place": "npu"', '"batch_gemm", "place": "layout"'),
        "기록이 빠진 연산이 있으면 실패": "\n".join(good.splitlines()[:3]),
        "기록의 연산 종류가 IR과 다르면 실패 (번호 어긋남)": good.replace('"ops": [0], "expect": "elementwise.pow2"', '"ops": [0], "expect": "elementwise.exp"'),
        "IR에 없는 번호를 기록하면 실패": good + "\n" + rec([9], "gemm", "npu"),
        "형식이 틀린 기록은 실패": good + "\nRNGD_EXEC {not json}",
    }
    for name, log in cases.items():
        check(not et.check(ops, et.parse_records(log)).ok, name)
    r = et.check(ops, et.parse_records(good + "\n" + rec([0], "elementwise.pow2", "npu")), scope="attention_0")
    check(not r.ok and any("범위" in i for i in r.issues), "대조 범위 밖의 연산을 기록하면 실패")
    check(et.check(ops, et.parse_records("\n".join(good.splitlines()[2:])), scope="attention_0").ok,
          "Attention 범위만 기록한 패턴 커널은 그 범위로 대조")
    saved_req = dict(et.EXEC_TRACE_REQUIRED)
    try:
        et.EXEC_TRACE_REQUIRED["probe_bin"] = "*"
        check(et.evaluate("probe_bin", "", ir)["status"] == "fail", "실행 기록이 필수인 커널이 기록을 내지 않으면 실패")
    finally:
        et.EXEC_TRACE_REQUIRED.clear()
        et.EXEC_TRACE_REQUIRED.update(saved_req)
    check(et.evaluate("other_bin", "", ir)["status"] == "none", "필수가 아닌 커널의 기록 없음은 「기록 없음」으로 표시")

    CPU_FALLBACK_OPS = et.CPU_FALLBACK_OPS
    check(isinstance(CPU_FALLBACK_OPS, dict) and all(v in et.FALLBACK_REASONS for v in CPU_FALLBACK_OPS.values()),
          "CPU 대체 표시 연산마다 사유 코드가 있고, 코드표에 설명이 있음 (rngd.exec_reason)")
    check(all(re.fullmatch(r"[a-z0-9-]+", k) for k in et.FALLBACK_REASONS), "사유 코드는 IR에 그대로 찍히는 ASCII")
    cargo = (ROOT / "kernels" / "Cargo.toml").read_text(encoding="utf-8")
    for bin_name in et.EXEC_TRACE_REQUIRED:
        m = re.search(r'name = "' + re.escape(bin_name) + r'"\s*\npath = "([^"]+)"', cargo)
        src = (ROOT / "kernels" / m.group(1)).read_text(encoding="utf-8") if m else ""
        check("report_exec(" in src or "llama_npu::" in src,
              f"실행 기록 필수 커널 {bin_name}이 실행 기록을 남기는 함수(report_exec, llama_npu)를 씀")

    # v0.11.0: 세 규모의 기본 모델 Level 3 커널은 모두 실행 기록 필수이고, 패턴 근거의 판정 대상이 레지스트리에 있음
    for scale, k in et.DECODER_KERNELS.items():
        check(et.EXEC_TRACE_REQUIRED.get(f"pilot_golden_{k['block']}") == "*"
              and et.EXEC_TRACE_REQUIRED.get(f"pilot_golden_{k['attn']}") == "attention_0",
              f"{scale}: Decoder Layer·Attention 패턴 커널이 실행 기록 필수")
        ev = et.pattern_evidence(**k)
        miss = [t for e in ev.values() for t in e["targets"] if t not in targets]
        check(not miss, f"{scale}: 패턴 근거의 판정 대상이 모두 레지스트리에 있음", str(miss))
    level3_bins = {info["kernel_bin"] for info in targets.values() if info["data_globs"]}
    check(level3_bins <= set(et.EXEC_TRACE_REQUIRED), "기준 데이터로 판정하는 Level 3 커널은 모두 실행 기록 필수",
          str(sorted(level3_bins - set(et.EXEC_TRACE_REQUIRED))))

    print(f"\n{'불변식 모두 만족' if not FAILS else f'위반 {len(FAILS)}건: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
