"""
Decoder Layer 기준 데이터 생성 (v0.10.0 실규모, v0.11.0 기본·중간 규모) — IR 변환에 쓰는 기본 모델에서 그대로 만든다

    python kernels/tools/gen_decoder_data.py --scale sim_small --data kernels/data      # 기본 규모 (저장소에 포함)
    python kernels/tools/gen_decoder_data.py --scale sim_mid   --data kernels/data      # 중간 규모 (저장소에 포함)
    python kernels/tools/gen_decoder_data.py --scale sim_full  --data <운영판 data 폴더> # 실규모 (운영판에서 생성)
    python -m rngd_pipeline.data_integrity --write        # 생성 뒤 체크섬 목록 갱신

v0.11.0부터 기본·중간 규모 Level 3도 실규모와 같은 방식이다. 이전에는 기본·중간 규모 Level 3가 커널 크기로 만든
합성 데이터나 IR과 연산 순서가 다른 커널로 모듈(RMSNorm, FFN, Attention, Full Block)을 따로 시험했다.

v0.9.2까지 실규모 Level 3의 기준 데이터(입력·가중치·기대값)는 이전 운영판에서 만든 파일이었고, 만든
스크립트가 저장소에 없었다. 또 그 데이터는 인과 마스크를 적용했지만 IR 변환에 쓰는 모델에는 마스크가
없어, 실규모에서 Level 1-2와 Level 3가 서로 다른 계산을 검증했다. 이 스크립트는 Level 1-2와 같은
함수(server.services.preset_verify.build_base_model("sim_full"): seed 42, 인과 마스크 포함)로 모델과
입력을 만들고, 그 모델에서 커널 입력과 기대값을 모두 만든다.

  만드는 파일 (접두사: 실규모 block_dim4096f_, 중간 규모 block_dim64f_, 기본 규모 block_dim16f_)
    x.bin                          입력 [8, dim] f32 (커널은 이 파일을 쓴다: RMSNorm은 f32로 계산)
    x_t{t}.bin                     입력, m16 타일(16행 × 256열 bf16, 앞 8행 사용, v0.9.2 커널 호환)
    input_norm_p{p}.bin            RMSNorm 가중치 512개씩 (bf16)
    post_attn_norm_p{p}.bin
    {q,k,v,o}_proj_n{n}_t{t}.bin   Linear 가중치 [N 512 × K 256] 타일 (bf16, nn.Linear의 [out, in] 배치)
    ffn_{gate,up,down}_n{n}_t{t}.bin
    expected_t{t}.bin              최종 출력 m16 타일 (bf16, v0.9.2 커널 호환)
    expected.bin                   최종 출력 [8, dim] f32
    stage_{이름}.bin               중간 출력 f32 — normed1(RMSNorm #1), q, k, v, softmax([헤드, 8, 8]), attn, o,
                                   h1(잔차 #1), normed2(RMSNorm #2), gate, silu, up, down
    provenance.json                생성 기록: 모델 구성, seed, 마스크, PyTorch 버전, 스크립트 SHA256, 파일별 SHA256

  기대값     PyTorch f32 모델의 출력(IR이 나타내는 계산 그대로). 중간 출력은 같은 실행에서 모듈 입출력을
             잡아 저장한다.
  자체 확인  저장한 bf16 파일만 읽어 커널과 같은 수식(f64)으로 다시 계산한 최종 출력이 PyTorch 출력과
             2% 이내인지 본다. 넘으면 타일 배치나 수식이 커널과 다른 것으로 보고 실패로 끝낸다
             (bf16 가중치 반올림만으로 생기는 차이는 1% 미만).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PREFIX = {"sim_full": "block_dim4096f", "sim_mid": "block_dim64f", "sim_small": "block_dim16f"}
P = PREFIX["sim_full"]          # main()에서 --scale에 맞춰 바꾼다
GK, PN, M16 = 256, 512, 16
SELF_CHECK_MAX = 0.02
STAGES = ("normed1", "q", "k", "v", "softmax", "attn", "o", "h1", "normed2", "gate", "silu", "up", "down")


def to_bf16_bytes(a: np.ndarray) -> bytes:
    """f32 → bf16 (가장 가까운 값으로 반올림, 동률은 짝수) 리틀 엔디언"""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def from_bf16_bytes(b: bytes) -> np.ndarray:
    return (np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def m16_tiles(x: np.ndarray) -> list[bytes]:
    """[seq, cols] → 256열씩 16행 타일 (남는 행·열은 0)"""
    seq, cols = x.shape
    out = []
    for t in range((cols + GK - 1) // GK):
        tile = np.zeros((M16, GK), np.float32)
        c = min(GK, cols - t * GK)
        tile[:seq, :c] = x[:, t * GK:t * GK + c]
        out.append(to_bf16_bytes(tile))
    return out


def weight_tiles(w: np.ndarray):
    """nn.Linear 가중치 [N, K] → (n, t, [512 × 256] bf16)"""
    n_out, k_in = w.shape
    for nt in range((n_out + PN - 1) // PN):
        for t in range((k_in + GK - 1) // GK):               # K가 256의 배수가 아니면 남는 열은 0
            tile = np.zeros((PN, GK), np.float32)
            rows, c = min(PN, n_out - nt * PN), min(GK, k_in - t * GK)
            tile[:rows, :c] = w[nt * PN:nt * PN + rows, t * GK:t * GK + c]
            yield nt, t, to_bf16_bytes(tile)


def norm_parts(w: np.ndarray) -> list[bytes]:
    out = []
    for p in range((w.size + 511) // 512):
        part = np.zeros(512, np.float32)
        c = min(512, w.size - p * 512)
        part[:c] = w[p * 512:p * 512 + c]
        out.append(to_bf16_bytes(part))
    return out


def build(scale: str = "sim_full"):
    """Level 1-2와 같은 모델·입력으로 PyTorch 실행, 중간 출력까지 잡는다."""
    import torch
    from server.services.preset_verify import _scale, build_base_model
    sd = _scale(scale)
    model, x = build_base_model(scale)
    cap: dict[str, np.ndarray] = {}
    a = model.self_attn
    # 훅은 None을 돌려줘야 한다 (값을 돌려주면 모듈 출력이 바뀜): dict.__setitem__은 None을 돌려준다
    a.capture = cap                                   # Softmax 출력 (models.LlamaAttention)
    hooks = [
        model.input_layernorm.register_forward_hook(lambda m, i, o: cap.__setitem__("normed1", o)),
        model.post_attention_layernorm.register_forward_hook(lambda m, i, o: cap.__setitem__("normed2", o)),
        a.q_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("q", o)),
        a.k_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("k", o)),
        a.v_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("v", o)),
        a.o_proj.register_forward_pre_hook(lambda m, i: cap.__setitem__("attn", i[0])),
        a.o_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o)),
        model.mlp.gate_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("gate", o)),
        model.mlp.up_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("up", o)),
        model.mlp.down_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("down", o)),
    ]
    with torch.no_grad():
        y = model(x)
    for h in hooks:
        h.remove()
    a.capture = None
    with torch.no_grad():                             # 모델 안의 계산과 같은 PyTorch 연산으로
        cap["h1"] = x + cap["o"]                      # x = x + self_attn(...)
        cap["silu"] = torch.nn.functional.silu(cap["gate"])
    stages = {k: v.detach().reshape(-1 if k == "softmax" else sd["seq"], sd["seq"] if k == "softmax" else -1)
                 .numpy().astype(np.float32) for k, v in cap.items()}
    return model, sd, x[0].numpy().astype(np.float32), y[0].numpy().astype(np.float32), stages, torch.__version__


def kernel_formula(files: dict[str, bytes], sd: dict) -> np.ndarray:
    """저장한 bf16 파일만으로 커널과 같은 수식(f64)을 계산한다 (자체 확인용)."""
    seq, dim, hidden = sd["seq"], sd["dim"], sd["hidden"]
    nh, nkv, hd = sd["n_heads"], sd["n_kv_heads"], sd["head_dim"]

    def tiles(prefix, cols):
        out = np.zeros((seq, cols))
        for t in range((cols + GK - 1) // GK):
            c = min(GK, cols - t * GK)
            out[:, t * GK:t * GK + c] = from_bf16_bytes(files[f"{prefix}_t{t}.bin"]).reshape(M16, GK)[:seq, :c]
        return out

    def norm(prefix):
        return np.concatenate([from_bf16_bytes(files[f"{prefix}_p{p}.bin"]) for p in range((dim + 511) // 512)])[:dim]

    def linear(x, prefix, n_out):
        out = np.zeros((seq, n_out))
        for nt in range((n_out + PN - 1) // PN):
            c = min(PN, n_out - nt * PN)
            for t in range((x.shape[1] + GK - 1) // GK):
                kc = min(GK, x.shape[1] - t * GK)
                w = from_bf16_bytes(files[f"{prefix}_n{nt}_t{t}.bin"]).reshape(PN, GK)
                out[:, nt * PN:nt * PN + c] += x[:, t * GK:t * GK + kc] @ w[:c, :kc].T
        return out

    def rms(x, w):
        return x / np.sqrt((x * x).mean(1, keepdims=True) + 1e-5) * w

    def rope(t, heads):
        half = hd // 2
        freq = np.arange(seq)[:, None] / 500000.0 ** (2 * np.arange(half)[None, :] / hd)
        cos = np.concatenate([np.cos(freq)] * 2, 1)[:, None, :]
        sin = np.concatenate([np.sin(freq)] * 2, 1)[:, None, :]
        r = t.reshape(seq, heads, hd)
        return r * cos + np.concatenate([-r[..., half:], r[..., :half]], -1) * sin

    x = tiles(f"{P}_x", dim)
    n1 = rms(x, norm(f"{P}_input_norm"))
    q, k, v = linear(n1, f"{P}_q_proj", dim), linear(n1, f"{P}_k_proj", nkv * hd), linear(n1, f"{P}_v_proj", nkv * hd)
    qr, kr, vv = rope(q, nh), rope(k, nkv), v.reshape(seq, nkv, hd)
    att = np.zeros((seq, nh, hd))
    mask = np.triu(np.ones((seq, seq), bool), 1)
    for h in range(nh):
        kv = h // (nh // nkv)
        s = qr[:, h] @ kr[:, kv].T / np.sqrt(hd)
        if sd.get("causal"):
            s[mask] = -np.inf
        s = np.exp(s - s.max(1, keepdims=True))
        att[:, h] = (s / s.sum(1, keepdims=True)) @ vv[:, kv]
    h1 = x + linear(att.reshape(seq, dim), f"{P}_o_proj", dim)
    n2 = rms(h1, norm(f"{P}_post_attn_norm"))
    g, u = linear(n2, f"{P}_ffn_gate", hidden), linear(n2, f"{P}_ffn_up", hidden)
    return h1 + linear(g / (1 + np.exp(-g)) * u, f"{P}_ffn_down", dim)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--scale", default="sim_full", choices=sorted(PREFIX), help="검증 규모 (기본: sim_full)")
    ap.add_argument("--data", required=True, help="커널 data 폴더")
    ap.add_argument("--check-only", action="store_true", help="자체 확인만 하고 파일을 쓰지 않음")
    a = ap.parse_args(argv)
    d = Path(a.data).expanduser()

    global P
    P = PREFIX[a.scale]
    model, sd, x, y, stages, torch_ver = build(a.scale)
    files: dict[str, bytes] = {}
    files[f"{P}_x.bin"] = np.ascontiguousarray(x, "<f4").tobytes()
    for t, b in enumerate(m16_tiles(x)):
        files[f"{P}_x_t{t}.bin"] = b
    for name, mod in (("input_norm", model.input_layernorm), ("post_attn_norm", model.post_attention_layernorm)):
        for p, b in enumerate(norm_parts(mod.weight.detach().numpy())):
            files[f"{P}_{name}_p{p}.bin"] = b
    lin = {"q_proj": model.self_attn.q_proj, "k_proj": model.self_attn.k_proj, "v_proj": model.self_attn.v_proj,
           "o_proj": model.self_attn.o_proj, "ffn_gate": model.mlp.gate_proj, "ffn_up": model.mlp.up_proj,
           "ffn_down": model.mlp.down_proj}
    for name, mod in lin.items():
        for nt, t, b in weight_tiles(mod.weight.detach().numpy()):
            files[f"{P}_{name}_n{nt}_t{t}.bin"] = b
    for t, b in enumerate(m16_tiles(y)):
        files[f"{P}_expected_t{t}.bin"] = b
    files[f"{P}_expected.bin"] = np.ascontiguousarray(y, "<f4").tobytes()
    for name in STAGES:
        files[f"{P}_stage_{name}.bin"] = np.ascontiguousarray(stages[name], "<f4").tobytes()

    out_k = kernel_formula(files, sd)
    rel = float(np.abs(out_k - y).max() / np.abs(y).max())
    print(f"자체 확인: 저장 파일(bf16)로 계산한 최종 출력 vs PyTorch f32 출력 상대 오차 {rel * 100:.4f}% "
          f"(허용 {SELF_CHECK_MAX * 100:g}%)")
    if not np.isfinite(rel) or rel > SELF_CHECK_MAX:
        print("중단: 타일 배치나 수식이 커널과 다릅니다. 파일을 쓰지 않았습니다.", file=sys.stderr)
        return 1

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prov = {
        "generator": "kernels/tools/gen_decoder_data.py", "generator_sha256": script_sha,
        "model": f"server.services.preset_verify.build_base_model('{a.scale}')",
        "config": {k: sd[k] for k in ("dim", "hidden", "n_heads", "n_kv_heads", "head_dim", "seq")},
        "seed": 42, "causal_mask": bool(sd.get("causal")), "torch": torch_ver,
        "self_check_rel": rel,
        "files": {n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())},
    }
    files[f"{P}_provenance.json"] = json.dumps(prov, ensure_ascii=False, indent=1).encode()
    total = sum(len(b) for b in files.values())
    if a.check_only:
        print(f"파일 {len(files)}개, {total / 1e6:.1f} MB (쓰지 않음)")
        return 0
    d.mkdir(parents=True, exist_ok=True)
    for name, b in files.items():
        (d / name).write_bytes(b)
    print(f"파일 {len(files)}개, {total / 1e6:.1f} MB 저장: {d}")
    print("다음: python -m rngd_pipeline.data_integrity --write  (체크섬 목록 갱신)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
