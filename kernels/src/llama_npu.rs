//! Llama-3.1 Decoder Layer를 NPU 특화 IR 표시대로 실행 (v0.10.0)
//!
//! 연산 번호는 NPU 특화 IR(server.services.preset_verify.build_base_model("sim_full"), 인과 마스크 포함,
//! rngd.* 연산 53개)에서 연산이 나타나는 순서다. 함수마다 report_exec로 연산별 실행 위치를 남기며,
//! Python(rngd_pipeline/exec_trace.py)이 IR 표시와 대조한다. IR이 바뀌어 번호가 어긋나면 기록의
//! expect(연산 종류)가 IR과 달라져 대조에서 실패한다.

use furiosa_opt_std::prelude::*;

use crate::npu::{expand_cols, expand_rows, ew_bin, ew_un, gemm_small, linear, reduce_rows, Bin, Red, Un};
use crate::report_exec;

#[derive(Clone, Copy)]
pub struct Cfg { pub seq: usize, pub dim: usize, pub hidden: usize, pub nh: usize, pub nkv: usize, pub hd: usize,
                 pub eps: f32, pub rope_base: f64, pub causal: bool }

/// 실규모 (Llama-3.1 8B, seq 8)
pub const FULL: Cfg = Cfg { seq: 8, dim: 4096, hidden: 14336, nh: 32, nkv: 8, hd: 128, eps: 1e-5,
                            rope_base: 500000.0, causal: true };

pub struct RmsIdx { pub pow2: usize, pub sum: usize, pub div: usize, pub add: usize, pub rsqrt: usize, pub mul_r: usize, pub mul_w: usize }
pub const RMS1: RmsIdx = RmsIdx { pow2: 0, sum: 1, div: 2, add: 3, rsqrt: 4, mul_r: 5, mul_w: 6 };
pub const RMS2: RmsIdx = RmsIdx { pow2: 39, sum: 40, div: 41, add: 42, rsqrt: 43, mul_r: 44, mul_w: 45 };
pub const RESIDUAL1: usize = 38;
pub const RESIDUAL2: usize = 52;

pub fn read_bytes(path: &str) -> Vec<u8> { std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")) }
pub fn read_f32(path: &str) -> Vec<f32> {
    read_bytes(path).chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks(2).map(|c| f32::from(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))).collect()
}
/// 512개씩 나눠 저장한 RMSNorm 가중치(bf16)
pub fn read_norm(prefix: &str, dim: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(dim);
    for p in 0..(dim + 511) / 512 { w.extend(bf16_bytes_to_f32(&read_bytes(&format!("data/{prefix}_p{p}.bin")))); }
    w.truncate(dim);
    w
}
/// 16행 × 256열 bf16 타일로 저장한 [seq, cols] 입력
pub fn read_m16(prefix: &str, seq: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * cols];
    for t in 0..(cols + 255) / 256 {
        let tile = bf16_bytes_to_f32(&read_bytes(&format!("data/{prefix}_t{t}.bin")));
        let c = 256.min(cols - t * 256);
        for s in 0..seq { out[s * cols + t * 256..s * cols + t * 256 + c].copy_from_slice(&tile[s * 256..s * 256 + c]); }
    }
    out
}
fn weights(prefix: &'static str) -> impl Fn(usize, usize) -> Vec<u8> {
    move |n, t| read_bytes(&format!("data/{prefix}_n{n}_t{t}.bin"))
}

async fn bin(ctx: &mut Device, idx: usize, expect: &str, op: Bin, a: &[f32], b: &[f32], note: &str) -> Vec<f32> {
    let (r, n) = ew_bin(ctx, op, a, b).await;
    report_exec(&[idx], expect, "npu", op.kernel(), n, note);
    r
}
async fn un(ctx: &mut Device, idx: usize, expect: &str, op: Un, a: &[f32], note: &str) -> Vec<f32> {
    let (r, n) = ew_un(ctx, op, a).await;
    report_exec(&[idx], expect, "npu", op.kernel(), n, note);
    r
}
async fn lin(ctx: &mut Device, idx: usize, x: &[f32], seq: usize, k_in: usize, n_out: usize, prefix: &'static str) -> Vec<f32> {
    let (r, g, a) = linear(ctx, x, seq, k_in, n_out, &weights(prefix)).await;
    report_exec(&[idx], "gemm", "npu", "gemm_m16_k1024+pilot_e2e_add", g + a,
                &format!("K 1024 분할 행렬 곱 {g}회, 부분합 NPU 덧셈 {a}회"));
    r
}

/// RMSNorm (연산 7개)
pub async fn rmsnorm(ctx: &mut Device, c: &Cfg, x: &[f32], w: &[f32], i: &RmsIdx) -> Vec<f32> {
    let sq = un(ctx, i.pow2, "elementwise.pow2", Un::Pow2, x, "").await;
    let (sum, n, k) = reduce_rows(ctx, Red::Sum, &sq, c.seq, c.dim).await;
    report_exec(&[i.sum], "reduce.sum", "npu", k, n, "행 단위 축소");
    let mean = bin(ctx, i.div, "elementwise.div", Bin::Div, &sum, &vec![c.dim as f32; c.seq], "").await;
    let ve = bin(ctx, i.add, "elementwise.add", Bin::Add, &mean, &vec![c.eps; c.seq], "").await;
    let r = un(ctx, i.rsqrt, "elementwise.rsqrt", Un::Rsqrt, &ve, "").await;
    let xn = bin(ctx, i.mul_r, "elementwise.mul", Bin::Mul, x, &expand_rows(&r, c.dim), "행별 값을 적재 시 펼침").await;
    bin(ctx, i.mul_w, "elementwise.mul", Bin::Mul, &xn, &expand_cols(w, c.seq), "가중치를 적재 시 펼침").await
}

fn rope_tables(c: &Cfg, heads: usize) -> (Vec<f32>, Vec<f32>) {
    // RoPE 상수 cos·sin [seq, heads, hd] (IR에서는 상수 텐서, 흡수 대상)
    let half = c.hd / 2;
    let (mut cos, mut sin) = (vec![0.0f32; c.seq * heads * c.hd], vec![0.0f32; c.seq * heads * c.hd]);
    for s in 0..c.seq { for h in 0..heads { for d in 0..c.hd {
        let j = d % half;
        let inv = 1.0 / c.rope_base.powf((2 * j) as f64 / c.hd as f64);
        let f = (s as f64 * inv) as f32;      // PyTorch와 같이 f32로 각도를 만든 뒤 cos·sin
        let i = (s * heads + h) * c.hd + d;
        cos[i] = f.cos();
        sin[i] = f.sin();
    }}}
    (cos, sin)
}

/// RoPE: x·cos + rotate_half(x)·sin (연산 4개: mul, negf, mul, add). x는 [seq, heads·hd].
async fn rope(ctx: &mut Device, c: &Cfg, x: &[f32], heads: usize, idx: [usize; 4]) -> Vec<f32> {
    let half = c.hd / 2;
    let (cos, sin) = rope_tables(c, heads);
    let xc = bin(ctx, idx[0], "elementwise.mul", Bin::Mul, x, &cos, "").await;
    let x2: Vec<f32> = (0..c.seq * heads).flat_map(|r| x[r * c.hd + half..(r + 1) * c.hd].to_vec()).collect();
    let nx2 = un(ctx, idx[1], "elementwise.negf", Un::Neg, &x2, "뒤쪽 절반만 적재").await;
    let mut rot = vec![0.0f32; x.len()];             // rotate_half의 이어 붙이기는 IR에서도 데이터 배치 연산
    for r in 0..c.seq * heads {
        rot[r * c.hd..r * c.hd + half].copy_from_slice(&nx2[r * half..(r + 1) * half]);
        rot[r * c.hd + half..(r + 1) * c.hd].copy_from_slice(&x[r * c.hd..r * c.hd + half]);
    }
    let rs = bin(ctx, idx[2], "elementwise.mul", Bin::Mul, &rot, &sin, "").await;
    bin(ctx, idx[3], "elementwise.add", Bin::Add, &xc, &rs, "").await
}

pub struct AttnOut { pub q: Vec<f32>, pub k: Vec<f32>, pub v: Vec<f32>, pub p: Vec<f32>, pub attn: Vec<f32>, pub o: Vec<f32> }

/// Attention (IR 연산 7~37). 입력은 RMSNorm #1 출력 [seq, dim].
/// 돌려주는 값: q·k·v 프로젝션(RoPE 전), Softmax 출력 p [헤드, seq, seq], 출력 프로젝션 전(attn), 출력 프로젝션 후(o)
pub async fn attention(ctx: &mut Device, c: &Cfg, normed: &[f32]) -> AttnOut {
    let (seq, hd, nh, nkv) = (c.seq, c.hd, c.nh, c.nkv);
    let kvd = nkv * hd;
    let q = lin(ctx, 7, normed, seq, c.dim, c.dim, "block_dim4096f_q_proj").await;
    let k = lin(ctx, 9, normed, seq, c.dim, kvd, "block_dim4096f_k_proj").await;
    let v = lin(ctx, 11, normed, seq, c.dim, kvd, "block_dim4096f_v_proj").await;
    for (i, what) in [(8, "q"), (10, "k"), (12, "v")] {
        report_exec(&[i], "transpose", "layout", "host-load", 0, &format!("{what} 헤드 축 재배치: 다음 커널 적재 시 배치"));
    }
    let qr = rope(ctx, c, &q, nh, [13, 14, 15, 16]).await;
    let kr = rope(ctx, c, &k, nkv, [17, 18, 19, 20]).await;
    report_exec(&[21, 23], "broadcast", "layout", "host-load", 0, "GQA kv 헤드 반복: 행렬 곱 적재 시 kv 헤드 h/4 사용");
    report_exec(&[22, 24], "broadcast", "layout", "host-load", 0, "입출력 크기가 같은 broadcast (값 변화 없음)");
    report_exec(&[25], "transpose", "layout", "host-load", 0, "Kᵀ: 행렬 곱 커널의 B 입력이 [N, K] 배치라 K를 그대로 적재");

    let nrep = nh / nkv;
    // QKᵀ (batch_gemm): 헤드별 [seq, hd]·[seq, hd]ᵀ
    let mut scores = vec![0.0f32; nh * seq * seq];
    for h in 0..nh {
        let kv = h / nrep;
        let a: Vec<f32> = (0..seq).flat_map(|s| qr[(s * nh + h) * hd..(s * nh + h + 1) * hd].to_vec()).collect();
        let b: Vec<f32> = (0..seq).flat_map(|s| kr[(s * nkv + kv) * hd..(s * nkv + kv + 1) * hd].to_vec()).collect();
        let sc = gemm_small(ctx, &a, &b, seq, seq, hd).await;
        scores[h * seq * seq..(h + 1) * seq * seq].copy_from_slice(&sc);
    }
    report_exec(&[26], "batch_gemm", "npu", "gemm_m16_k256", nh, "헤드별 1회, 0 채움(M 8→16, K 128→256, N 8→512)");
    let scale = 1.0 / (hd as f32).sqrt();
    let sc = bin(ctx, 27, "elementwise.mul", Bin::Mul, &scores, &vec![scale; scores.len()], "스케일 상수").await;
    let mask: Vec<f32> = (0..nh * seq * seq).map(|i| { let (r, col) = ((i / seq) % seq, i % seq);
                                                      if c.causal && col > r { f32::MIN } else { 0.0 } }).collect();
    let sm = bin(ctx, 28, "elementwise.add", Bin::Add, &sc, &mask, "인과 마스크 상수 (f32 최솟값)").await;
    let rows = nh * seq;
    let (mx, n, kn) = reduce_rows(ctx, Red::Max, &sm, rows, seq).await;
    report_exec(&[29], "reduce.max", "npu", kn, n, "행 단위 축소");
    let sh = bin(ctx, 30, "elementwise.sub", Bin::Sub, &sm, &expand_rows(&mx, seq), "행별 최댓값을 적재 시 펼침").await;
    let ex = un(ctx, 31, "elementwise.exp", Un::Exp, &sh, "").await;
    let (sum, n, kn) = reduce_rows(ctx, Red::Sum, &ex, rows, seq).await;
    report_exec(&[32], "reduce.sum", "npu", kn, n, "행 단위 축소");
    let p = bin(ctx, 33, "elementwise.div", Bin::Div, &ex, &expand_rows(&sum, seq), "행별 합을 적재 시 펼침").await;

    // 가중합 (batch_gemm): 헤드별 P[seq, seq]·V[seq, hd]
    let mut attn = vec![0.0f32; seq * c.dim];
    for h in 0..nh {
        let kv = h / nrep;
        let ph = &p[h * seq * seq..(h + 1) * seq * seq];
        let vt: Vec<f32> = (0..hd).flat_map(|d| (0..seq).map(move |j| (d, j)).collect::<Vec<_>>())
            .map(|(d, j)| v[j * kvd + kv * hd + d]).collect();             // [N=hd, K=seq] 적재
        let o = gemm_small(ctx, ph, &vt, seq, hd, seq).await;
        for s in 0..seq { attn[s * c.dim + h * hd..s * c.dim + (h + 1) * hd].copy_from_slice(&o[s * hd..(s + 1) * hd]); }
    }
    report_exec(&[34], "batch_gemm", "npu", "gemm_m16_k256", nh, "헤드별 1회, V를 [N=hd, K=seq]로 적재, 0 채움");
    report_exec(&[35], "transpose", "layout", "host-load", 0, "헤드 축 복원: 출력 프로젝션 적재 시 배치");
    report_exec(&[36], "broadcast", "layout", "host-load", 0, "입출력 크기가 같은 broadcast (값 변화 없음)");
    let o = lin(ctx, 37, &attn, seq, c.dim, c.dim, "block_dim4096f_o_proj").await;
    AttnOut { q, k, v, p, attn, o }
}

/// FFN (IR 연산 46~51): down(silu(gate(x)) · up(x)). 돌려주는 값: (gate, SiLU 출력, up, down)
pub async fn ffn(ctx: &mut Device, c: &Cfg, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let g = lin(ctx, 46, x, c.seq, c.dim, c.hidden, "block_dim4096f_ffn_gate").await;
    let sg = un(ctx, 47, "elementwise.sigmoid", Un::Sigmoid, &g, "").await;
    let si = bin(ctx, 48, "elementwise.mul", Bin::Mul, &g, &sg, "SiLU = x·sigmoid(x)").await;
    let u = lin(ctx, 49, x, c.seq, c.dim, c.hidden, "block_dim4096f_ffn_up").await;
    let m = bin(ctx, 50, "elementwise.mul", Bin::Mul, &si, &u, "").await;
    let d = lin(ctx, 51, &m, c.seq, c.hidden, c.dim, "block_dim4096f_ffn_down").await;
    (g, si, u, d)
}

pub async fn residual(ctx: &mut Device, idx: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    bin(ctx, idx, "elementwise.add", Bin::Add, a, b, "잔차 연결").await
}
