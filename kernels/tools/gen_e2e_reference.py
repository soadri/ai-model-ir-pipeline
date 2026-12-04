"""
기본 규모 Attention·Full Block Level 3 기준 데이터 생성 (v0.8.0)

    python kernels/tools/gen_e2e_reference.py [--out kernels/data]

2차 자체 점검(2026. 12.)에서 v0.8.0의 전체 원소 비교로 바꾼 뒤, 기존 기준 데이터(attn_e2e_*, block_e2e_*)의
두 가지 문제가 드러나 이 스크립트로 다시 만들었다.
  1) 기대값이 저장된 입력·가중치로 수식을 정확히 계산한 값(f64)과 약 30% 달랐다 (생성 방법 기록 없음).
  2) 가중치를 규모 조정 없이 만들어 softmax 점수가 최대 311까지 커지고 512행 중 405행이 거의 원-핫이었다.
     이 경우 NPU gemm 출력의 bf16 반올림만으로 결과가 f64 대비 17% 달라져, 올바른 구현도 판정할 수 없다.
     (앞 8개 원소만 비교하던 때에는 마침 안정적인 0행만 비교해 드러나지 않았다.)

생성 규칙 (재현 가능):
  - seed 42. 입력 x ~ N(0, 1), 가중치는 nn.Linear 기본 초기화와 같은 U(-1/√fan_in, 1/√fan_in). 저장은 bf16.
  - 기대값: 저장된 bf16 입력·가중치를 그대로 읽어 커널과 같은 수식을 **f64로 중간 반올림 없이** 계산한 뒤 bf16으로 저장.
    커널은 NPU gemm 출력(bf16) 등 중간 반올림이 있으므로, 둘의 차이가 곧 NPU 경로의 수치 오차다.
  - 수식은 kernels/src/pilot_golden_attn_e2e.rs, pilot_golden_block_e2e.rs와 같다:
      Attention : softmax(Q Kᵀ / √512) V Woᵀ,  Q=x Wqᵀ, K=x Wkᵀ, V=x Wvᵀ  (x [512,64], W [512,64], Wo [64,512])
      Full Block: h = x + Attention(rmsnorm(x)),  out = h + (silu(n Wgateᵀ) ⊙ (n Wupᵀ)) Wdownᵀ,  n = rmsnorm(h)
                  rmsnorm(v) = v / √(mean(v²) + 1e-6) (가중치 없음)
"""
import argparse
from pathlib import Path

import numpy as np
import torch

M, K, N = 512, 64, 512


def to_bf16(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def save(path: Path, a: np.ndarray) -> None:
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16)
    path.write_bytes(t.view(torch.int16).numpy().astype("<i2").tobytes())


def load(path: Path, shape) -> np.ndarray:
    u = np.frombuffer(path.read_bytes(), dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape).astype(np.float64)


def linear_init(g: torch.Generator, out_f: int, in_f: int) -> np.ndarray:
    bound = 1.0 / np.sqrt(in_f)
    return ((torch.rand(out_f, in_f, generator=g, dtype=torch.float64) * 2 - 1) * bound).numpy()


def softmax(s: np.ndarray) -> np.ndarray:
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def rmsnorm(v: np.ndarray) -> np.ndarray:
    return v / np.sqrt((v * v).mean(1, keepdims=True) + 1e-6)


def attention(x, wq, wk, wv, wo):
    q, k, v = x @ wq.T, x @ wk.T, x @ wv.T
    return softmax(q @ k.T / np.sqrt(N)) @ v @ wo.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data"))
    out = Path(ap.parse_args().out)

    for prefix, seed in (("attn_e2e", 42), ("block_e2e", 43)):
        g = torch.Generator().manual_seed(seed)
        arrays = {"x": torch.randn(M, K, generator=g, dtype=torch.float64).numpy(),
                  "wq": linear_init(g, N, K), "wk": linear_init(g, N, K), "wv": linear_init(g, N, K),
                  "wo": linear_init(g, K, N)}
        if prefix == "block_e2e":
            arrays.update({"w_gate": linear_init(g, N, K), "w_up": linear_init(g, N, K), "w_down": linear_init(g, K, N)})
        for name, a in arrays.items():
            save(out / f"{prefix}_{name}.bin", a)
        # 기대값은 저장된 bf16 값을 다시 읽어 계산 (커널이 읽는 값과 똑같은 입력)
        r = {name: load(out / f"{prefix}_{name}.bin", a.shape) for name, a in arrays.items()}
        if prefix == "attn_e2e":
            exp = attention(r["x"], r["wq"], r["wk"], r["wv"], r["wo"])
        else:
            h = r["x"] + attention(rmsnorm(r["x"]), r["wq"], r["wk"], r["wv"], r["wo"])
            n = rmsnorm(h)
            gate, up = n @ r["w_gate"].T, n @ r["w_up"].T
            exp = h + (gate / (1 + np.exp(-gate)) * up) @ r["w_down"].T
        save(out / f"{prefix}_expected.bin", exp)
        print(f"{prefix}: 파일 {len(arrays) + 1}개, 기대값 최대 절댓값 {np.abs(exp).max():.4f}")


if __name__ == "__main__":
    main()
