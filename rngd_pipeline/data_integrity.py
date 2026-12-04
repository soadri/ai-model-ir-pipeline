"""
data_integrity.py — Level 3 기준 데이터 체크섬 확인 (v0.8.0, 2차 자체 점검 F-18 조치)

Level 3 커널은 기준 데이터(입력, 가중치, 기대값)를 data/ 아래 파일에서 읽는다. 이전에는 이 파일이
바뀌어도 실행 중에 알 수 없었고, 2차 자체 점검에서 기대값 한 원소를 바꾸거나(M-07) 실규모 가중치
타일 하나를 0으로 만들어도(M-08) 검증이 통과했다. 이 모듈은 커널을 실행하기 전에 그 커널이 쓰는
기준 데이터를 체크섬 목록(data/SHA256SUMS)과 대조하고, 하나라도 다르거나 목록에 없으면 실패로
판정하게 한다(실패 기본값).

  - 대상 파일: 레지스트리 judgment_targets.data_globs (data/ 기준 경로 패턴)
  - local 백엔드: 이 프로세스가 직접 SHA-256을 계산 (파일 크기·수정 시각이 같으면 이전 결과 재사용)
  - docker 백엔드: 커널이 실제로 읽는 컨테이너 작업 디렉토리에서 sha256sum -c로 확인
    (기준 체크섬 목록은 호스트의 목록을 보내므로, 컨테이너 안의 목록이 바뀌어도 영향을 받지 않음)

체크섬 목록 만들기 (운영판처럼 저장소 밖의 데이터를 쓰는 환경에서, 원본과 대조를 마친 뒤 한 번):
    python -m rngd_pipeline.data_integrity --write
"""
from __future__ import annotations

import fnmatch
import hashlib
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import config

MANIFEST_NAME = "SHA256SUMS"
_cache: dict[str, tuple[tuple[int, int, int], str]] = {}


def manifest_path() -> Path:
    return config.KERNEL_DATA_DIR / MANIFEST_NAME


def load_manifest(path: Path | None = None) -> dict[str, str]:
    path = path or manifest_path()
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*").strip()] = parts[0].lower()
    return out


def _sha256(path: Path) -> str:
    st = path.stat()
    key = (st.st_size, st.st_mtime_ns, st.st_ino)
    hit = _cache.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _cache[str(path)] = (key, digest)
    return digest


def _select(manifest: dict[str, str], globs: list[str]) -> tuple[dict[str, str], list[str]]:
    selected, empty = {}, []
    for g in globs:
        hits = {n: d for n, d in manifest.items() if fnmatch.fnmatchcase(n, g)}
        if not hits:
            empty.append(g)
        selected.update(hits)
    return selected, empty


def verify(globs: list[str]) -> dict:
    """globs에 해당하는 기준 데이터를 체크섬 목록과 대조한다. 결과: {ok, reason, checked, ...}"""
    t0 = time.time()
    mpath = manifest_path()
    if not mpath.is_file():
        return {"ok": False, "reason": f"체크섬 목록 없음 ({mpath})", "checked": 0}
    manifest = load_manifest(mpath)
    manifest_digest = hashlib.sha256(mpath.read_bytes()).hexdigest()
    selected, empty = _select(manifest, globs)
    if empty:
        return {"ok": False, "reason": f"체크섬 목록에 대상이 없음: {', '.join(empty)}", "checked": 0,
                "manifest_sha256": manifest_digest}

    if config.KERNEL_BACKEND == "docker":
        bad = _verify_docker(selected)
    else:
        bad = []
        for name, digest in sorted(selected.items()):
            p = config.KERNEL_DATA_DIR / name
            if not p.is_file():
                bad.append(f"{name}: 파일 없음")
            elif _sha256(p) != digest:
                bad.append(f"{name}: 체크섬 불일치")
    result = {"ok": not bad, "checked": len(selected), "elapsed_s": round(time.time() - t0, 2),
              "manifest_sha256": manifest_digest, "globs": globs}
    result["reason"] = (f"{len(bad)}개 불일치: {'; '.join(bad[:5])}" if bad
                        else f"기준 데이터 {len(selected)}개 체크섬 일치")
    if bad:
        result["mismatch"] = bad[:50]
    return result


def _verify_docker(selected: dict[str, str]) -> list[str]:
    lines = "".join(f"{d}  {n}\n" for n, d in sorted(selected.items()))
    cmd = f"cd {shlex.quote(config.DOCKER_WORK_DIR)}/data && sha256sum -c --quiet - 2>&1; echo RC=$?"
    try:
        r = subprocess.run(["docker", "exec", "-i", config.DOCKER_CONTAINER, "bash", "-c", cmd],
                           input=lines, capture_output=True, text=True, timeout=600)
    except Exception as e:  # noqa: BLE001
        return [f"컨테이너에서 확인 실패: {e}"]
    out = (r.stdout or "") + (r.stderr or "")
    if "RC=0" in out:
        return []
    bad = [line.strip() for line in out.splitlines() if line.strip() and not line.startswith("RC=")]
    return bad or ["컨테이너에서 확인 실패 (sha256sum 종료 코드 0 아님)"]


def write_manifest(data_dir: Path | None = None, extra: list[str] | None = None) -> Path:
    """data/ 아래 .bin 파일과 extra(data/ 기준 상대 경로)의 체크섬 목록을 만든다."""
    data_dir = data_dir or config.KERNEL_DATA_DIR
    names = sorted(p.name for p in data_dir.glob("*.bin") if p.is_file())
    names += [e for e in (extra or []) if (data_dir / e).is_file()]
    out = data_dir / MANIFEST_NAME
    out.write_text("".join(f"{_sha256(data_dir / n)}  {n}\n" for n in names), encoding="utf-8")
    return out


def _main(argv: list[str]) -> int:
    if "--write" in argv:
        extra = ["../src/reference_data_golden_rmsnorm_e2e.rs", "../src/reference_data_rmsnorm_dim64.rs"]
        out = write_manifest(extra=extra)
        print(f"체크섬 목록 작성: {out} ({len(load_manifest(out))}개)")
        return 0
    from . import registry
    ok = True
    for target, t in registry.load_judgment_targets().items():
        if not t["data_globs"]:
            continue
        r = verify(t["data_globs"])
        ok &= r["ok"]
        print(f"  {'✓' if r['ok'] else '✗'} {target:16s} {r['reason']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
