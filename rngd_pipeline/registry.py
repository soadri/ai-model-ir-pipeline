"""
registry.py
===========
rngd_registry.db를 읽어, 대시보드(dashboard_app.py)와 파이프라인(e2e_pipeline.py)이
필요로 하는 데이터 구조를 반환하는 헬퍼 모듈.

설계 원칙:
- 이 모듈만 DB를 알고 있다. dashboard_app.py / e2e_pipeline.py는 이 모듈을 import하기만 한다.
- 반환 타입은 기존 dict 구조와 호환을 유지해 대시보드 코드 수정을 최소화한다.
- 모든 함수는 읽기 전용. DB는 registry/rngd_registry.sql 로부터 최초 1회 생성된다.
"""

import sqlite3
from pathlib import Path
from functools import lru_cache

from . import config

DB_PATH = config.REGISTRY_DB


def _sql_digest() -> str:
    import hashlib
    return hashlib.sha256(config.REGISTRY_SQL.read_bytes()).hexdigest()


def build_db(force: bool = False) -> Path:
    """SQL 덤프(registry/rngd_registry.sql)로부터 레지스트리 DB를 생성한다.

    SQL 파일이 바뀌면(판정 기준 변경 포함) 다음 접근 때 DB를 다시 만든다. 이전에는 DB가 한 번
    만들어지면 SQL을 고쳐도 반영되지 않아, 화면과 판정이 서로 다른 기준을 볼 수 있었다.
    """
    digest = _sql_digest()
    stamp = DB_PATH.with_suffix(".db.sha256")
    if DB_PATH.exists() and not force and stamp.exists() and stamp.read_text().strip() == digest:
        return DB_PATH
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DB_PATH.with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(config.REGISTRY_SQL.read_text(encoding="utf-8"))
        con.commit()
    finally:
        con.close()
    tmp.replace(DB_PATH)
    stamp.write_text(digest)
    for fn in (load_op_mappings, load_tolerances, load_tolerance_families, load_judgment_targets):
        fn.cache_clear()
    return DB_PATH


def _con() -> sqlite3.Connection:
    build_db()
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


# ──────────────────────────────────────────────────────────────────────────────
# 파이프라인(e2e_pipeline.py)이 사용하는 함수
# ──────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_op_mappings() -> dict:
    """
    rewrite_to_rngd()가 참조하는 linalg → rngd 매핑을 DB에서 읽어 반환한다.

    반환 예시:
    {
        "arith_binary": {"arith.addf": "add", "arith.subf": "sub", ...},
        "math_unary":   {"math.rsqrt": "rsqrt"},
        "contraction":  {"linalg.batch_matmul": "batch_gemm", ...},
        "special":      {"pow2": {"family": "elementwise", "source_op": "linalg.generic(math.powf, 지수=2.0)"}},
    }
    """
    con = _con()
    rows = con.execute(
        "SELECT op_name, family, source_op, target_op FROM ops WHERE status='done'"
    ).fetchall()
    con.close()

    arith_binary, math_unary, contraction, special = {}, {}, {}, {}
    for r in rows:
        src = r["source_op"]
        op = r["op_name"]
        if r["family"] == "elementwise":
            if "arith." in src:
                # "linalg.generic(arith.addf)" → "arith.addf"
                inner = src.split("(")[-1].rstrip(")")
                arith_binary[inner] = op
            elif "math.powf" in src:
                special["pow2"] = {"family": r["family"], "source_op": src}
            elif "math." in src:
                inner = src.split("(")[-1].rstrip(")")
                math_unary[inner] = op
        elif r["family"] == "contraction":
            # "linalg.batch_matmul" → "batch_gemm"
            math_unary_key = src.split("(")[0].strip()
            contraction[math_unary_key] = op

    return {
        "arith_binary": arith_binary,
        "math_unary": math_unary,
        "contraction": contraction,
        "special": special,
    }


@lru_cache(maxsize=1)
def load_tolerances() -> dict[str, str]:
    """op_name → 허용 오차 표시 문자열 (화면 표시용). 판정에는 load_tolerance_families()를 쓴다."""
    con = _con()
    rows = con.execute("SELECT op_name, tolerance FROM ops").fetchall()
    con.close()
    return {r["op_name"]: r["tolerance"] for r in rows}


@lru_cache(maxsize=1)
def load_tolerance_families() -> dict[str, dict]:
    """연산 계열 → 판정 기준 {rel_tol, ref_floor, basis}. Level 3 판정의 유일한 기준 출처."""
    con = _con()
    rows = con.execute("SELECT family, rel_tol, ref_floor, basis FROM tolerance_families").fetchall()
    con.close()
    return {r["family"]: {"rel_tol": float(r["rel_tol"]), "ref_floor": float(r["ref_floor"]),
                          "basis": r["basis"]} for r in rows}


@lru_cache(maxsize=1)
def load_judgment_targets() -> dict[str, dict]:
    """커널 측정 이름 → {module, family, kernel_bin, data_globs, note}"""
    con = _con()
    rows = con.execute("SELECT target, module, family, kernel_bin, data_globs, note FROM judgment_targets").fetchall()
    con.close()
    return {r["target"]: {"module": r["module"], "family": r["family"], "kernel_bin": r["kernel_bin"],
                          "data_globs": [g.strip() for g in (r["data_globs"] or "").split(",") if g.strip()],
                          "note": r["note"]} for r in rows}


def format_tolerance(family: str) -> str:
    """판정 기준을 화면·레지스트리 표시 문자열로 (ops.tolerance와 같아야 함)"""
    f = load_tolerance_families()[family]
    if f["rel_tol"] == 0:
        return f"오차 0 ({family})"
    return f"rel<={f['rel_tol'] * 100:g}%, 분모 하한 {f['ref_floor']:g} ({family})"


# ──────────────────────────────────────────────────────────────────────────────
# 대시보드(dashboard_app.py)가 사용하는 함수
# ──────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_supported_ops() -> list[str]:
    """SUPPORTED_OPS 리스트를 DB에서 읽어 반환 (family, op_name 순 정렬)."""
    con = _con()
    rows = con.execute(
        "SELECT op_name FROM ops WHERE status='done' ORDER BY family, op_name"
    ).fetchall()
    con.close()
    # 대시보드 버튼 표시 순서를 맞추기 위해 family 내에서 원래 순서를 보존
    order = ["add", "sub", "mul", "div", "rsqrt", "pow2",
             "batch_gemm", "gemm", "dot_product"]
    db_ops = {r["op_name"] for r in rows}
    return [op for op in order if op in db_ops] + \
        [r["op_name"] for r in rows if r["op_name"] not in order]


@lru_cache(maxsize=1)
def load_op_groups() -> dict[str, str]:
    """OP_GROUPS 딕셔너리를 DB에서 읽어 반환."""
    con = _con()
    rows = con.execute("SELECT op_name, family FROM ops WHERE status='done'").fetchall()
    con.close()
    return {r["op_name"]: r["family"] for r in rows}


@lru_cache(maxsize=1)
def load_op_metadata() -> dict[str, dict]:
    """
    OP_METADATA 딕셔너리를 DB에서 재구성해 반환.
    기존 dashboard_app.py의 딕셔너리 구조와 완전히 호환된다.
    """
    con = _con()
    ops = con.execute("SELECT * FROM ops WHERE status='done'").fetchall()
    con.close()

    result = {}
    for row in ops:
        op = row["op_name"]
        family_label = _family_display(row["family"], op)
        meta: dict = {
            "family":       family_label,
            "source_op":    row["source_op"] + " → " + row["target_op"],
            "dtype":        row["dtype"],
            "tolerance":    row["tolerance"],
            "compares":     row["compares"] or "",
            "meaning_pass": row["meaning_pass"] or "",
            "meaning_fail": row["meaning_fail"] or "",
            "detail":       row["detail"] or "",
        }
        if row["experimental"]:
            meta["experimental"] = True
        result[op] = meta

    return result


def invalidate_cache() -> None:
    """DB가 변경된 뒤 캐시를 무효화할 때 사용."""
    load_op_mappings.cache_clear()
    load_tolerances.cache_clear()
    load_supported_ops.cache_clear()
    load_op_groups.cache_clear()
    load_op_metadata.cache_clear()


# ──────────────────────────────────────────────────────────────────────────────
# 내부 헬퍼
# ──────────────────────────────────────────────────────────────────────────────

def _family_display(family: str, op_name: str) -> str:
    """DB의 'elementwise'/'contraction' 값을 대시보드 표시용 한국어로 변환."""
    unary_ops = {"rsqrt", "pow2"}
    if family == "elementwise":
        if op_name in unary_ops:
            return "Elementwise (Family A, 단항)"
        return "Elementwise (Family A)"
    if family == "contraction":
        labels = {
            "gemm":        "Contraction (Family B, 배치 없음)",
            "dot_product": "Contraction (Family B, 벡터 내적)",
        }
        return labels.get(op_name, "Contraction (Family B)")
    return family


# ──────────────────────────────────────────────────────────────────────────────
# CLI 디버그 출력
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== supported_ops ===")
    print(load_supported_ops())

    print("\n=== op_groups ===")
    print(load_op_groups())

    print("\n=== op_mappings (파이프라인용) ===")
    m = load_op_mappings()
    for k, v in m.items():
        print(f"  {k}: {v}")


# ──────────────────────────────────────────────────────────────────────────────
# 대시보드 「변환 규칙」 화면이 사용하는 함수 (읽기 전용)
# ──────────────────────────────────────────────────────────────────────────────

RULE_FIELDS = ("op_name", "family", "source_op", "target_op", "dtype", "tolerance",
               "experimental", "status", "compares", "meaning_pass", "meaning_fail", "detail")


def _rule(row) -> dict:
    d = {k: row[k] for k in RULE_FIELDS}
    d["experimental"] = bool(d["experimental"])
    return d


def list_rules() -> list[dict]:
    """변환 규칙 전체 (계열, 연산 이름 순)."""
    with _con() as con:
        rows = con.execute(f"SELECT {', '.join(RULE_FIELDS)} FROM ops ORDER BY family, op_name").fetchall()
    return [_rule(r) for r in rows]


def get_rule(op_name: str):
    """연산 이름으로 변환 규칙 하나. 없으면 None."""
    with _con() as con:
        row = con.execute(f"SELECT {', '.join(RULE_FIELDS)} FROM ops WHERE op_name = ?", (op_name,)).fetchone()
    return _rule(row) if row else None
