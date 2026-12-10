"""
exec_trace.py — 연산별 실행 위치 기록과 IR 표시 대조 (v0.10.0)

NPU 특화 IR은 연산마다 실행 위치를 표시한다. 표시가 없으면 NPU, `rngd.exec = "cpu_fallback"`이면
CPU 대체이며, CPU 대체에는 사유(`rngd.exec_reason`)가 함께 붙는다. 그런데 표시만으로는 검증 커널이
그 연산을 실제로 어디서 실행했는지 알 수 없다. v0.9.2까지는 IR이 NPU로 표시한 연산 다수를 검증 커널이
CPU에서 계산했고, 이 차이를 자동으로 찾는 장치가 없었다.

이 모듈은 다음 원칙으로 그 차이를 판정한다.

  실행 기록   검증 커널은 IR 연산마다 실제 실행 위치를 `RNGD_EXEC {json}` 한 줄로 출력한다
              (kernels/src/lib.rs의 report_exec). 형식:
                {"ops":[연산 번호...], "expect":"elementwise.pow2", "place":"npu",
                 "kernel":"pilot_e2e_pow2", "launches":16, "note":"..."}
              연산 번호는 NPU 특화 IR에서 rngd.* 연산을 나타나는 순서로 센 번호(0부터)이다.
  위치 종류   npu           NPU 시뮬레이터에서 vISA 커널로 실행
              layout        값을 바꾸지 않는 데이터 배치(transpose, broadcast)를 다음 커널에 적재할 때 처리
              cpu_fallback  IR이 CPU 대체로 표시한 연산을 CPU에서 실행
              cpu           IR 표시 없이 CPU에서 실행 (항상 위반)
  대조 규칙   1) 범위 안의 모든 연산에 기록이 있어야 한다.
              2) 기록의 expect(연산 종류.op)가 IR의 그 번호 연산과 같아야 한다(IR이 바뀌어 번호가 밀리면 실패).
              3) IR 표시가 NPU이면 위치는 npu여야 한다. layout은 transpose·broadcast에만 허용한다.
              4) IR 표시가 cpu_fallback이면 위치는 cpu_fallback이어야 한다(표시와 실행이 같아야 하므로
                 NPU에서 실행했다면 표시를 고쳐야 한다).
              5) 범위 밖이거나 IR에 없는 번호를 기록하면 실패한다.
  실패 기본값 기록이 하나도 없는 커널은 「실행 기록 없음」이며, 실행 기록을 요구하는 커널(EXEC_TRACE_REQUIRED)이면
              Level 3 실패로 판정한다.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

EXEC_RE = re.compile(r"^RNGD_EXEC (\{.*\})\s*$", re.M)
OP_RE = re.compile(r'"rngd\.(\w+)"')
ATTR_RE = re.compile(r'(\w+(?:\.\w+)?) = "([^"]*)"')

PLACES = ("npu", "layout", "cpu_fallback", "cpu")
LAYOUT_KINDS = {"transpose", "broadcast"}
PLACE_LABEL = {"npu": "NPU", "layout": "적재 시 배치", "cpu_fallback": "CPU 대체", "cpu": "CPU(표시 없음)"}

# CPU 대체로 표시하는 연산과 그 사유 코드 (IR 변환 때 rngd.exec / rngd.exec_reason으로 붙음).
# IR 속성은 ASCII로 출력되므로 사유는 짧은 코드로 붙이고, 설명은 FALLBACK_REASONS에 둔다.
# 사유는 시뮬레이터나 vISA가 그 연산을 실행할 수 없다는 확인 결과여야 하며, 확인 시험은
# kernels/src/probe_sim.rs에 둔다.
# v0.10.0: Reduce를 NPU에서 실행하게 되어(행 단위 축소 커널) CPU 대체로 표시하는 연산이 없다.
# v0.9.2까지는 rngd.reduce를 「시뮬레이터가 독립 Reduce를 처리하지 않음」으로 CPU 대체 표시했으나,
# 2026-12-10 확인 시험에서 furiosa-opt 0.10 기능 시뮬레이터가 행 단위 합·최댓값을 실행함을 확인했다.
CPU_FALLBACK_OPS: dict[str, str] = {}
FALLBACK_REASONS: dict[str, str] = {
    "verify-kernel-not-ported": ("검증 커널이 아직 CPU에서 계산함. furiosa-opt 0.10 기능 시뮬레이터에서 "
                                 "행 단위 축소 실행을 확인했으며(2026-12-10) NPU로 옮기는 중"),
    "simulator-unsupported": "연동 중인 시뮬레이터 버전이 이 연산을 실행하지 못함 (확인 시험: kernels/src/probe_sim.rs)",
    "visa-unsupported": "vISA에 이 연산을 실행할 명령이 없음 (확인 시험: kernels/src/probe_sim.rs)",
}

# 실행 기록을 요구하는 커널 → 대조 범위 ("*" = 모든 연산, 그 밖에는 rngd.fusion 그룹 이름)
# 커널을 IR 표시대로 실행하도록 바꾸면 여기에 넣는다. 넣은 커널은 기록이 없거나 어긋나면 Level 3 실패.
EXEC_TRACE_REQUIRED: dict[str, str] = {
    "pilot_golden_block_dim4096f": "*",              # 실규모 Decoder Layer 전체 (v0.10.0)
    "pilot_golden_attn_dim4096": "attention_0",      # 실규모 Attention 패턴 (v0.10.0)
    "pilot_golden_block_dim64f": "*",                # 중간 규모 Decoder Layer 전체 (v0.11.0)
    "pilot_golden_attn_dim64": "attention_0",        # 중간 규모 Attention 패턴 (v0.11.0)
    "pilot_golden_block_dim16f": "*",                # 기본 규모 Decoder Layer 전체 (v0.11.0)
    "pilot_golden_attn_dim16": "attention_0",        # 기본 규모 Attention 패턴 (v0.11.0)
}

# 규모별 Decoder Layer·Attention 패턴 커널과 측정 이름(기준 데이터 접두사) — v0.11.0부터 세 규모가 같은 구조
DECODER_KERNELS: dict[str, dict[str, str]] = {
    "sim_full":  {"block": "block_dim4096f", "attn": "attn_dim4096"},
    "sim_mid":   {"block": "block_dim64f",   "attn": "attn_dim64"},
    "sim_small": {"block": "block_dim16f",   "attn": "attn_dim16"},
}


@dataclass
class IrOp:
    idx: int
    kind: str                 # elementwise, gemm, reduce, ...
    op: str | None            # op 속성 (pow2, sum, ...)
    marked: str               # npu | cpu_fallback
    reason: str | None        # rngd.exec_reason
    fusion: list[str]

    @property
    def signature(self) -> str:
        return f"{self.kind}.{self.op}" if self.op else self.kind


@dataclass
class OpRow:
    idx: int
    signature: str
    marked: str
    places: list[str] = field(default_factory=list)
    kernels: list[str] = field(default_factory=list)
    launches: int = 0
    notes: list[str] = field(default_factory=list)
    status: str = "ok"        # ok | missing | mismatch
    reason: str = ""


@dataclass
class ExecCheck:
    ok: bool
    scope: str
    rows: list[OpRow]
    issues: list[str]
    summary: dict

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rows"] = [asdict(r) for r in self.rows]
        return d


def parse_ir_ops(rngd_ops: list[str]) -> list[IrOp]:
    """NPU 특화 IR의 rngd.* 연산 줄 목록 → IrOp 목록 (순서 = 연산 번호)"""
    out = []
    for i, line in enumerate(rngd_ops):
        m = OP_RE.search(line)
        if not m:
            continue
        attrs = dict(ATTR_RE.findall(line))
        fusion = [g.strip() for g in attrs.get("rngd.fusion", "").strip("[]").split(",") if g.strip()]
        out.append(IrOp(idx=len(out), kind=m.group(1), op=attrs.get("op"),
                        marked="cpu_fallback" if attrs.get("rngd.exec") == "cpu_fallback" else "npu",
                        reason=attrs.get("rngd.exec_reason"), fusion=fusion))
    return out


def parse_records(log: str) -> list[dict]:
    """커널 출력에서 실행 기록 줄을 모두 읽는다 (형식이 틀린 줄은 형식 오류 항목으로 남김)"""
    recs = []
    for m in EXEC_RE.finditer(log or ""):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            recs.append({"_error": f"JSON 형식 오류: {m.group(1)[:80]}"})
            continue
        recs.append(d)
    return recs


def scope_indices(ir_ops: list[IrOp], scope: str) -> list[int]:
    if scope == "*":
        return [o.idx for o in ir_ops]
    return [o.idx for o in ir_ops if scope in o.fusion]


def check(ir_ops: list[IrOp], records: list[dict], scope: str = "*") -> ExecCheck:
    """실행 기록을 IR 표시와 대조한다."""
    in_scope = set(scope_indices(ir_ops, scope))
    by_idx = {o.idx: o for o in ir_ops}
    rows = {i: OpRow(i, by_idx[i].signature, by_idx[i].marked) for i in sorted(in_scope)}
    issues: list[str] = []

    if not in_scope:
        issues.append(f"대조 범위 '{scope}'에 해당하는 IR 연산이 없음")
    for r in records:
        if "_error" in r:
            issues.append(f"실행 기록 {r['_error']}")
            continue
        ops, expect, place = r.get("ops"), r.get("expect"), r.get("place")
        kernel, launches, note = str(r.get("kernel", "")), r.get("launches", 0), r.get("note", "")
        if not isinstance(ops, list) or not ops or place not in PLACES or not isinstance(expect, str):
            issues.append(f"실행 기록 형식 오류: {json.dumps(r, ensure_ascii=False)[:120]}")
            continue
        for i in ops:
            if not isinstance(i, int) or i not in by_idx:
                issues.append(f"#{i}: IR에 없는 연산 번호 (기록 {expect}, {kernel})")
                continue
            if i not in in_scope:
                issues.append(f"#{i}: 대조 범위 '{scope}' 밖의 연산을 기록함 ({expect}, {kernel})")
                continue
            row, o = rows[i], by_idx[i]
            row.places.append(place)
            if kernel and kernel not in row.kernels:
                row.kernels.append(kernel)
            row.launches += int(launches or 0)
            if note:
                row.notes.append(str(note))
            problem = ""
            if expect != o.signature:
                problem = f"기록은 {expect}, IR은 {o.signature} (IR이 바뀌었거나 번호가 어긋남)"
            elif place == "cpu":
                problem = "IR 표시 없이 CPU에서 실행"
            elif o.marked == "npu" and place == "cpu_fallback":
                problem = "IR은 NPU로 표시했는데 CPU 대체로 실행"
            elif o.marked == "npu" and place == "layout" and o.kind not in LAYOUT_KINDS:
                problem = f"계산 연산({o.kind})을 데이터 배치로 처리"
            elif o.marked == "cpu_fallback" and place != "cpu_fallback":
                problem = f"IR은 CPU 대체로 표시했는데 {PLACE_LABEL[place]}로 실행 (표시를 고쳐야 함)"
            if problem:
                row.status, row.reason = "mismatch", problem
                issues.append(f"#{i} {o.signature}: {problem}")

    for row in rows.values():
        if not row.places:
            row.status, row.reason = "missing", "실행 기록 없음"
            issues.append(f"#{row.idx} {row.signature}: 실행 기록 없음")

    counted = [r for r in rows.values() if r.status == "ok"]
    summary = {
        "total": len(rows),
        "npu": sum(1 for r in counted if set(r.places) == {"npu"}),
        "layout": sum(1 for r in counted if set(r.places) == {"layout"}),
        "cpu_fallback": sum(1 for r in counted if set(r.places) == {"cpu_fallback"}),
        "mixed_ok": sum(1 for r in counted if len(set(r.places)) > 1),
        "missing": sum(1 for r in rows.values() if r.status == "missing"),
        "mismatch": sum(1 for r in rows.values() if r.status == "mismatch"),
        "launches": sum(r.launches for r in rows.values()),
    }
    return ExecCheck(ok=not issues, scope=scope, rows=list(rows.values()), issues=issues, summary=summary)


def evaluate(bin_name: str, log: str, rngd_ops: list[str] | None) -> dict:
    """Level 3 결과에 붙일 실행 기록 대조 결과.

    Returns: {"required": bool, "status": "ok|fail|none", "reason": str, "check": ExecCheck.to_dict() | None}
    """
    required = bin_name in EXEC_TRACE_REQUIRED
    records = parse_records(log)
    if not records:
        return {"required": required, "status": "fail" if required else "none",
                "reason": "실행 기록 없음" + (" (이 커널은 실행 기록이 필수)" if required else " (IR 표시대로 실행하도록 바꾸기 전의 커널)"),
                "check": None}
    if not rngd_ops:
        return {"required": required, "status": "fail", "reason": "대조할 NPU 특화 IR을 만들지 못함", "check": None}
    res = check(parse_ir_ops(rngd_ops), records, EXEC_TRACE_REQUIRED.get(bin_name, "*"))
    s = res.summary
    reason = (f"IR 표시와 실행 위치 일치: 연산 {s['total']}개 (NPU {s['npu']}, 적재 시 배치 {s['layout']}, "
              f"CPU 대체 {s['cpu_fallback']}), 커널 실행 {s['launches']}회") if res.ok else \
             (f"IR 표시와 실행 위치 불일치 {len(res.issues)}건: " + "; ".join(res.issues[:3])
              + (" 외" if len(res.issues) > 3 else ""))
    return {"required": required, "status": "ok" if res.ok else "fail", "reason": reason, "check": res.to_dict()}


# 복합 패턴별 NPU 검증 근거 (v0.10.0, v0.11.0부터 세 규모): 성능지표 항목 4(패턴 단위 NPU 검증)를 설정값 대신 검증 결과에서 센다.
# 패턴 하나가 「NPU 검증됨」이려면 (1) 그 패턴 그룹의 IR 연산이 모두 실행 기록과 IR 표시가 맞고 CPU에서 실행한
# 연산이 없으며(CPU 대체 포함), (2) 패턴 출력을 기준값과 비교한 판정 대상이 모두 통과해야 한다.
def pattern_evidence(block: str, attn: str) -> dict[str, dict]:
    """Decoder Layer 커널(측정 이름 block)과 Attention 패턴 커널(attn)로 패턴별 근거를 만든다."""
    bb, ab = f"pilot_golden_{block}", f"pilot_golden_{attn}"
    return {
        "RMSNORM":   {"bin": bb, "groups": ["rmsnorm_0", "rmsnorm_1"], "targets": [f"{block}_normed1", f"{block}_normed2"]},
        "ATTENTION": {"bin": ab, "groups": ["attention_0"], "targets": [attn, f"{attn}_core"]},
        "SOFTMAX":   {"bin": bb, "groups": ["softmax_0"], "targets": [f"{block}_softmax"]},
        "SILU":      {"bin": bb, "groups": ["silu_0"], "targets": [f"{block}_silu"]},
        "RESIDUAL":  {"bin": bb, "groups": ["residual_0", "residual_1"], "targets": [f"{block}_h1", block]},
        "FFN":       {"bin": bb, "groups": ["ffn_0"], "targets": [f"{block}_down"]},
    }


PATTERN_EVIDENCE: dict[str, dict] = pattern_evidence(**DECODER_KERNELS["sim_full"])   # 이전 호출 방식 호환 (실규모)


def _evidence_for(checks: list[dict]) -> dict[str, dict]:
    bins = {c.get("e2e_bin") for c in checks}
    for k in DECODER_KERNELS.values():
        if f"pilot_golden_{k['block']}" in bins:
            return pattern_evidence(**k)
    return PATTERN_EVIDENCE


def pattern_verification(checks: list[dict], rngd_ops: list[str] | None, evidence: dict | None = None) -> dict:
    """Level 3 결과(실행 위치 대조 포함)에서 패턴별 NPU 검증 여부를 정한다. evidence를 주지 않으면 결과의 커널로 규모를 정한다."""
    evidence = evidence or _evidence_for(checks)
    ir = parse_ir_ops(rngd_ops or [])
    passed: dict[str, bool] = {}
    by_bin: dict[str, dict] = {}
    for c in checks:
        if c.get("target"):
            passed[c["target"]] = bool(c.get("target_passed", c.get("passed")))   # 최종 출력 자체의 판정
        for st in c.get("stages") or []:
            passed[st["target"]] = bool(st.get("passed"))
        by_bin[c.get("e2e_bin")] = c
    out = {}
    for name, ev in evidence.items():
        c = by_bin.get(ev["bin"])
        idxs = [o.idx for o in ir if any(g in o.fusion for g in ev["groups"])]
        reasons = []
        if c is None:
            reasons.append(f"검증 커널 {ev['bin']} 결과 없음")
        else:
            et = c.get("exec_trace") or {}
            rows = {r["idx"]: r for r in ((et.get("check") or {}).get("rows") or [])}
            if et.get("status") != "ok":
                reasons.append(f"실행 위치 대조 {et.get('status', '없음')}")
            if not idxs:
                reasons.append("IR에서 패턴 그룹을 찾지 못함")
            missing = [i for i in idxs if i not in rows]
            if missing:
                reasons.append(f"실행 기록 범위 밖 연산 {missing[:5]}")
            on_cpu = [i for i in idxs if i in rows and set(rows[i]["places"]) & {"cpu", "cpu_fallback"}]
            if on_cpu:
                reasons.append(f"CPU에서 실행한 연산 {on_cpu[:5]}")
            failed = [t for t in ev["targets"] if not passed.get(t)]
            if failed:
                reasons.append(f"패턴 출력 판정 실패·없음: {', '.join(failed)}")
        ok = not reasons
        out[name] = {"verified": ok, "ops": len(idxs), "targets": ev["targets"], "kernel": ev["bin"],
                     "reason": (f"연산 {len(idxs)}개 IR 표시대로 NPU 실행, 패턴 출력 {len(ev['targets'])}곳 통과" if ok
                                else "; ".join(reasons))}
    return {"patterns": out, "verified": sum(1 for v in out.values() if v["verified"]), "total": len(out)}
