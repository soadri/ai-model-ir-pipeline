"""
실규모 Decoder Layer 중간 출력 기준 데이터 생성 (v0.9.0, 2차 자체 점검 F-27 조치)

    python3 kernels/tools/gen_dim4096f_stages.py --data <커널 data 폴더> [--check-only]

실규모 E2E는 Decoder Layer의 최종 출력만 비교해, 층 안의 일부 연산 오류가 잔차 연결에 희석되었다
(q_proj 가중치 타일 하나를 0으로 만들어도 출력 상대 오차 0.62% → 0.73%로 기준 5% 안). 이 스크립트는
운영판의 실규모 데이터(입력·가중치 타일)를 그대로 읽어 중간 출력 8곳의 기대값을 f64로 계산해 저장하고,
커널(pilot_golden_block_dim4096f)은 같은 8곳의 측정값을 출력한다. 판정은 레지스트리 기준(contraction 5%)이다.

  중간 출력   q·k·v 프로젝션, Attention 출력(출력 프로젝션 전), 출력 프로젝션, FFN gate·up, FFN down
  저장 형식   block_dim4096f_stage_<이름>.bin — f32 리틀 엔디언, [seq, 열] 행 우선
  수식        kernels/src/pilot_golden_block_dim4096f.rs와 같다 (RMSNorm eps 1e-5, RoPE base 500000,
              인과 마스크, GQA 32/8 헤드, head_dim 128, SiLU 게이트 FFN). 중간 반올림 없이 f64로 계산.

자체 확인: 같은 계산의 최종 출력을 저장된 기대값(block_dim4096f_expected_t*.bin)과 비교해 상대 오차가
2%를 넘으면 수식이나 데이터 형식이 커널과 다른 것으로 보고 아무것도 쓰지 않고 멈춘다.
생성 뒤에는 체크섬 목록을 갱신해야 판정이 통과한다(기존 데이터를 먼저 확인한 뒤 목록에 추가):
    python3 -m rngd_pipeline.data_integrity --write
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

DIM, HIDDEN, NH, NKV, HD, SEQ = 4096, 14336, 32, 8, 128, 8
KVD = NKV * HD
GK, PN = 256, 512
EPS = 1e-5
ROPE_BASE = 500000.0
STAGES = ("q", "k", "v", "attn", "o", "gate", "up", "down")
SELF_CHECK_MAX = 0.02


def bf16(path: Path) -> np.ndarray:
    u = np.frombuffer(path.read_bytes(), dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


def load_tiles(d: Path, prefix: str, cols_total: int) -> np.ndarray:
    """m16 타일(16행 × 256열, 앞 SEQ행 사용) → [SEQ, cols_total]"""
    out = np.zeros((SEQ, cols_total))
    for t in range((cols_total + GK - 1) // GK):
        cols = min(GK, cols_total - t * GK)
        tile = bf16(d / f"{prefix}_t{t}.bin").reshape(16, GK)
        out[:, t * GK:t * GK + cols] = tile[:SEQ, :cols]
    return out


def load_norm(d: Path, prefix: str) -> np.ndarray:
    w = np.zeros(DIM)
    for p in range((DIM + 511) // 512):
        part = bf16(d / f"{prefix}_p{p}.bin")
        c = min(512, DIM - p * 512)
        w[p * 512:p * 512 + c] = part[:c]
    return w


def linear(d: Path, x: np.ndarray, prefix: str, n_out: int) -> np.ndarray:
    """커널의 kn_tiled_gemm과 같은 타일 배치로 가중치를 읽어 x Wᵀ를 f64로 계산 (타일 단위로 읽어 메모리 절약)"""
    in_dim = x.shape[1]
    out = np.zeros((SEQ, n_out))
    for nt in range((n_out + PN - 1) // PN):
        n0, ncol = nt * PN, min(PN, n_out - nt * PN)
        for t in range(in_dim // GK):
            w = bf16(d / f"{prefix}_n{nt}_t{t}.bin").reshape(PN, GK)        # [N, K]
            out[:, n0:n0 + ncol] += x[:, t * GK:(t + 1) * GK] @ w[:ncol].T
    return out


def rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(1, keepdims=True) + EPS) * w


def rope(t: np.ndarray, heads: int) -> np.ndarray:
    half = HD // 2
    pos = np.arange(SEQ)[:, None]
    freq = pos / ROPE_BASE ** (2 * np.arange(half)[None, :] / HD)
    cos = np.concatenate([np.cos(freq)] * 2, 1)[:, None, :]
    sin = np.concatenate([np.sin(freq)] * 2, 1)[:, None, :]
    x = t.reshape(SEQ, heads, HD)
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return (x * cos + rot * sin).reshape(SEQ, heads * HD)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    qr, kr = rope(q, NH).reshape(SEQ, NH, HD), rope(k, NKV).reshape(SEQ, NKV, HD)
    vv = v.reshape(SEQ, NKV, HD)
    out = np.zeros((SEQ, NH, HD))
    mask = np.triu(np.ones((SEQ, SEQ), dtype=bool), 1)
    for h in range(NH):
        kv = h // (NH // NKV)
        s = qr[:, h] @ kr[:, kv].T / np.sqrt(HD)
        s[mask] = -np.inf
        s = np.exp(s - s.max(1, keepdims=True))
        out[:, h] = (s / s.sum(1, keepdims=True)) @ vv[:, kv]
    return out.reshape(SEQ, DIM)


def compute(d: Path) -> tuple[dict, np.ndarray]:
    p = "block_dim4096f"
    x = load_tiles(d, f"{p}_x", DIM)
    n1 = rmsnorm(x, load_norm(d, f"{p}_input_norm"))
    st = {"q": linear(d, n1, f"{p}_q_proj", DIM), "k": linear(d, n1, f"{p}_k_proj", KVD),
          "v": linear(d, n1, f"{p}_v_proj", KVD)}
    st["attn"] = attention(st["q"], st["k"], st["v"])
    st["o"] = linear(d, st["attn"], f"{p}_o_proj", DIM)
    h1 = x + st["o"]
    n2 = rmsnorm(h1, load_norm(d, f"{p}_post_attn_norm"))
    st["gate"] = linear(d, n2, f"{p}_ffn_gate", HIDDEN)
    st["up"] = linear(d, n2, f"{p}_ffn_up", HIDDEN)
    mid = st["gate"] / (1.0 + np.exp(-st["gate"])) * st["up"]
    st["down"] = linear(d, mid, f"{p}_ffn_down", DIM)
    return st, h1 + st["down"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", required=True, help="커널 data 폴더 (block_dim4096f_*.bin이 있는 곳)")
    ap.add_argument("--check-only", action="store_true", help="자체 확인만 하고 파일을 쓰지 않음")
    a = ap.parse_args(argv)
    d = Path(a.data).expanduser()
    stages, out = compute(d)
    expected = load_tiles(d, "block_dim4096f_expected", DIM)
    rel = float(np.abs(out - expected).max() / np.abs(expected).max())
    print(f"자체 확인: 최종 출력(f64) vs 저장된 기대값 상대 오차 {rel * 100:.4f}% (허용 {SELF_CHECK_MAX * 100:g}%)")
    if not np.isfinite(rel) or rel > SELF_CHECK_MAX:
        print("중단: 수식 또는 데이터 형식이 커널과 다릅니다. 파일을 쓰지 않았습니다.", file=sys.stderr)
        return 1
    for name in STAGES:
        a_ = np.ascontiguousarray(stages[name], dtype="<f4")
        path = d / f"block_dim4096f_stage_{name}.bin"
        if not a.check_only:
            path.write_bytes(a_.tobytes())
        print(f"  {path.name:34s} [{SEQ}, {a_.shape[1]}]  최대 |값| {np.abs(a_).max():.4g}"
              + ("  (쓰지 않음)" if a.check_only else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
