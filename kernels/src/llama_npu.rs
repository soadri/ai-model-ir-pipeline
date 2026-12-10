//! Llama Decoder Layer를 NPU 특화 IR 표시대로 실행 (v0.10.0 실규모, v0.11.0 기본·중간 규모)
//!
//! 연산 번호는 NPU 특화 IR(server.services.preset_verify.build_base_model(규모))에서 rngd.* 연산이
//! 나타나는 순서다. 세 규모의 IR은 연산 순서가 같고, 기본 규모는 GQA broadcast가 2개 적고(헤드 1개),
//! 실규모는 인과 마스크 덧셈이 하나 더 있다(Idx). 함수마다 report_exec로 연산별 실행 위치를 남기며,
//! Python(rngd_pipeline/exec_trace.py)이 IR 표시와 대조한다. IR이 바뀌어 번호가 어긋나면 기록의
//! expect(연산 종류)가 IR과 달라져 대조에서 실패한다.

use furiosa_opt_std::prelude::*;

use crate::npu::{expand_cols, expand_rows, ew_bin, ew_un, gemm_small, linear, reduce_rows, Bin, Red, Un};
use crate::{report_exec, report_measure};

#[derive(Clone, Copy)]
pub struct Cfg { pub seq: usize, pub dim: usize, pub hidden: usize, pub nh: usize, pub nkv: usize, pub hd: usize,
                 pub eps: f32, pub rope_base: f64, pub causal: bool }

pub struct RmsIdx { pub pow2: usize, pub sum: usize, pub div: usize, pub add: usize, pub rsqrt: usize, pub mul_r: usize, pub mul_w: usize }
const fn rms_at(i: usize) -> RmsIdx { RmsIdx { pow2: i, sum: i + 1, div: i + 2, add: i + 3, rsqrt: i + 4, mul_r: i + 5, mul_w: i + 6 } }

/// 규모별 NPU 특화 IR 연산 번호. 0~20번(RMSNorm #1, q·k·v 프로젝션과 재배치, RoPE)은 세 규모가 같다.
pub struct Idx {
    pub rms1: RmsIdx,
    pub bc_rep: &'static [usize],   // GQA kv 헤드 반복 broadcast
    pub bc_same: &'static [usize],  // 입출력 크기가 같은 broadcast
    pub kt: usize, pub qk: usize, pub scale: usize, pub mask: Option<usize>,
    pub max: usize, pub sub: usize, pub exp: usize, pub sum: usize, pub div: usize, pub sv: usize,
    pub tback: usize, pub bc_back: Option<usize>, pub o: usize, pub res1: usize, pub rms2: RmsIdx,
    pub gate: usize, pub sig: usize, pub silu: usize, pub up: usize, pub mul: usize, pub down: usize, pub res2: usize,
}

/// 규모: 모델 구성, IR 연산 번호, 기준 데이터 접두사, 측정 이름
pub struct Scale { pub cfg: Cfg, pub idx: Idx, pub prefix: &'static str, pub attn: &'static str, pub title: &'static str }

/// 실규모 (Llama-3.1 8B, seq 8, 인과 마스크) — IR 연산 53개
pub const FULL: Scale = Scale {
    cfg: Cfg { seq: 8, dim: 4096, hidden: 14336, nh: 32, nkv: 8, hd: 128, eps: 1e-5, rope_base: 500000.0, causal: true },
    idx: Idx { rms1: rms_at(0), bc_rep: &[21, 23], bc_same: &[22, 24], kt: 25, qk: 26, scale: 27, mask: Some(28),
               max: 29, sub: 30, exp: 31, sum: 32, div: 33, sv: 34, tback: 35, bc_back: Some(36), o: 37, res1: 38,
               rms2: rms_at(39), gate: 46, sig: 47, silu: 48, up: 49, mul: 50, down: 51, res2: 52 },
    prefix: "block_dim4096f", attn: "attn_dim4096", title: "Llama-3.1 8B Decoder Layer (dim 4096)",
};
/// 중간 규모 (dim 64, 헤드 8, KV 헤드 2) — IR 연산 52개
pub const MID: Scale = Scale {
    cfg: Cfg { seq: 8, dim: 64, hidden: 128, nh: 8, nkv: 2, hd: 8, eps: 1e-5, rope_base: 500000.0, causal: false },
    idx: Idx { rms1: rms_at(0), bc_rep: &[21, 23], bc_same: &[22, 24], kt: 25, qk: 26, scale: 27, mask: None,
               max: 28, sub: 29, exp: 30, sum: 31, div: 32, sv: 33, tback: 34, bc_back: Some(35), o: 36, res1: 37,
               rms2: rms_at(38), gate: 45, sig: 46, silu: 47, up: 48, mul: 49, down: 50, res2: 51 },
    prefix: "block_dim64f", attn: "attn_dim64", title: "Llama Decoder Layer 중간 규모 (dim 64, GQA)",
};
/// 기본 규모 (dim 16, 헤드 1) — IR 연산 49개. KV 헤드 반복(n_rep=1)이 broadcast 2개로 나타나고 헤드 복원 뒤 broadcast가 없다.
pub const SMALL: Scale = Scale {
    cfg: Cfg { seq: 8, dim: 16, hidden: 8, nh: 1, nkv: 1, hd: 16, eps: 1e-5, rope_base: 500000.0, causal: false },
    idx: Idx { rms1: rms_at(0), bc_rep: &[], bc_same: &[21, 22], kt: 23, qk: 24, scale: 25, mask: None,
               max: 26, sub: 27, exp: 28, sum: 29, div: 30, sv: 31, tback: 32, bc_back: None, o: 33, res1: 34,
               rms2: rms_at(35), gate: 42, sig: 43, silu: 44, up: 45, mul: 46, down: 47, res2: 48 },
    prefix: "block_dim16f", attn: "attn_dim16", title: "Llama Decoder Layer 기본 규모 (dim 16)",
};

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
fn weights(prefix: String) -> impl Fn(usize, usize) -> Vec<u8> {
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
async fn lin(ctx: &mut Device, idx: usize, x: &[f32], seq: usize, k_in: usize, n_out: usize, prefix: String) -> Vec<f32> {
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

/// Attention (IR 연산 7번부터 출력 프로젝션까지, rngd.fusion "attention_0"). 입력은 RMSNorm #1 출력 [seq, dim].
/// 돌려주는 값: q·k·v 프로젝션(RoPE 전), Softmax 출력 p [헤드, seq, seq], 출력 프로젝션 전(attn), 출력 프로젝션 후(o)
pub async fn attention(ctx: &mut Device, sc: &Scale, normed: &[f32]) -> AttnOut {
    let (c, ix, p) = (&sc.cfg, &sc.idx, sc.prefix);
    let (seq, hd, nh, nkv) = (c.seq, c.hd, c.nh, c.nkv);
    let kvd = nkv * hd;
    let q = lin(ctx, 7, normed, seq, c.dim, c.dim, format!("{p}_q_proj")).await;
    let k = lin(ctx, 9, normed, seq, c.dim, kvd, format!("{p}_k_proj")).await;
    let v = lin(ctx, 11, normed, seq, c.dim, kvd, format!("{p}_v_proj")).await;
    for (i, what) in [(8, "q"), (10, "k"), (12, "v")] {
        report_exec(&[i], "transpose", "layout", "host-load", 0, &format!("{what} 헤드 축 재배치: 다음 커널 적재 시 배치"));
    }
    let qr = rope(ctx, c, &q, nh, [13, 14, 15, 16]).await;
    let kr = rope(ctx, c, &k, nkv, [17, 18, 19, 20]).await;
    let nrep = nh / nkv;
    if !ix.bc_rep.is_empty() {
        report_exec(ix.bc_rep, "broadcast", "layout", "host-load", 0,
                    &format!("GQA kv 헤드 반복: 행렬 곱 적재 시 kv 헤드 h/{nrep} 사용"));
    }
    if !ix.bc_same.is_empty() {
        report_exec(ix.bc_same, "broadcast", "layout", "host-load", 0, "입출력 크기가 같은 broadcast (값 변화 없음)");
    }
    report_exec(&[ix.kt], "transpose", "layout", "host-load", 0, "Kᵀ: 행렬 곱 커널의 B 입력이 [N, K] 배치라 K를 그대로 적재");

    // QKᵀ (batch_gemm): 헤드별 [seq, hd]·[seq, hd]ᵀ
    let mut scores = vec![0.0f32; nh * seq * seq];
    for h in 0..nh {
        let kv = h / nrep;
        let a: Vec<f32> = (0..seq).flat_map(|s| qr[(s * nh + h) * hd..(s * nh + h + 1) * hd].to_vec()).collect();
        let b: Vec<f32> = (0..seq).flat_map(|s| kr[(s * nkv + kv) * hd..(s * nkv + kv + 1) * hd].to_vec()).collect();
        let sc_h = gemm_small(ctx, &a, &b, seq, seq, hd).await;
        scores[h * seq * seq..(h + 1) * seq * seq].copy_from_slice(&sc_h);
    }
    report_exec(&[ix.qk], "batch_gemm", "npu", "gemm_m16_k256", nh,
                &format!("헤드별 1회, 0 채움(M {seq}→16, K {hd}→256, N {seq}→512)"));
    let scale = 1.0 / (hd as f32).sqrt();
    let mut sm = bin(ctx, ix.scale, "elementwise.mul", Bin::Mul, &scores, &vec![scale; scores.len()], "스케일 상수").await;
    if let Some(mi) = ix.mask {
        let mask: Vec<f32> = (0..nh * seq * seq).map(|i| { let (r, col) = ((i / seq) % seq, i % seq);
                                                          if c.causal && col > r { f32::MIN } else { 0.0 } }).collect();
        sm = bin(ctx, mi, "elementwise.add", Bin::Add, &sm, &mask, "인과 마스크 상수 (f32 최솟값)").await;
    }
    let rows = nh * seq;
    let (mx, n, kn) = reduce_rows(ctx, Red::Max, &sm, rows, seq).await;
    report_exec(&[ix.max], "reduce.max", "npu", kn, n, "행 단위 축소");
    let sh = bin(ctx, ix.sub, "elementwise.sub", Bin::Sub, &sm, &expand_rows(&mx, seq), "행별 최댓값을 적재 시 펼침").await;
    let ex = un(ctx, ix.exp, "elementwise.exp", Un::Exp, &sh, "").await;
    let (sum, n, kn) = reduce_rows(ctx, Red::Sum, &ex, rows, seq).await;
    report_exec(&[ix.sum], "reduce.sum", "npu", kn, n, "행 단위 축소");
    let pr = bin(ctx, ix.div, "elementwise.div", Bin::Div, &ex, &expand_rows(&sum, seq), "행별 합을 적재 시 펼침").await;

    // 가중합 (batch_gemm): 헤드별 P[seq, seq]·V[seq, hd]
    let mut attn = vec![0.0f32; seq * c.dim];
    for h in 0..nh {
        let kv = h / nrep;
        let ph = &pr[h * seq * seq..(h + 1) * seq * seq];
        let vt: Vec<f32> = (0..hd).flat_map(|d| (0..seq).map(move |j| (d, j)).collect::<Vec<_>>())
            .map(|(d, j)| v[j * kvd + kv * hd + d]).collect();             // [N=hd, K=seq] 적재
        let o = gemm_small(ctx, ph, &vt, seq, hd, seq).await;
        for s in 0..seq { attn[s * c.dim + h * hd..s * c.dim + (h + 1) * hd].copy_from_slice(&o[s * hd..(s + 1) * hd]); }
    }
    report_exec(&[ix.sv], "batch_gemm", "npu", "gemm_m16_k256", nh, "헤드별 1회, V를 [N=hd, K=seq]로 적재, 0 채움");
    report_exec(&[ix.tback], "transpose", "layout", "host-load", 0, "헤드 축 복원: 출력 프로젝션 적재 시 배치");
    if let Some(bi) = ix.bc_back {
        report_exec(&[bi], "broadcast", "layout", "host-load", 0, "입출력 크기가 같은 broadcast (값 변화 없음)");
    }
    let o = lin(ctx, ix.o, &attn, seq, c.dim, c.dim, format!("{p}_o_proj")).await;
    AttnOut { q, k, v, p: pr, attn, o }
}

/// FFN: down(silu(gate(x)) · up(x)). 돌려주는 값: (gate, SiLU 출력, up, down)
pub async fn ffn(ctx: &mut Device, sc: &Scale, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (c, ix, p) = (&sc.cfg, &sc.idx, sc.prefix);
    let g = lin(ctx, ix.gate, x, c.seq, c.dim, c.hidden, format!("{p}_ffn_gate")).await;
    let sg = un(ctx, ix.sig, "elementwise.sigmoid", Un::Sigmoid, &g, "").await;
    let si = bin(ctx, ix.silu, "elementwise.mul", Bin::Mul, &g, &sg, "SiLU = x·sigmoid(x)").await;
    let u = lin(ctx, ix.up, x, c.seq, c.dim, c.hidden, format!("{p}_ffn_up")).await;
    let m = bin(ctx, ix.mul, "elementwise.mul", Bin::Mul, &si, &u, "").await;
    let d = lin(ctx, ix.down, &m, c.seq, c.hidden, c.dim, format!("{p}_ffn_down")).await;
    (g, si, u, d)
}

pub async fn residual(ctx: &mut Device, idx: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    bin(ctx, idx, "elementwise.add", Bin::Add, a, b, "잔차 연결").await
}

fn stage(p: &str, name: &str) -> Vec<f32> { read_f32(&format!("data/{p}_stage_{name}.bin")) }

fn summary(title: &str, t0: std::time::Instant, expected: &[f32], out: &[f32]) {
    use std::sync::atomic::Ordering::Relaxed;
    println!("\n=== {title} — IR 표시대로 NPU 실행 ===");
    println!("  총 GEMM: {}회", crate::npu::GEMM_LAUNCHES.load(Relaxed));
    println!("  총 커널 실행: {}회", crate::npu::ALL_LAUNCHES.load(Relaxed));
    println!("  elapsed: {:.2}s", t0.elapsed().as_secs_f64());
    for i in 0..8.min(out.len()) {
        println!("  [{}] exp={:.6} act={:.6} diff={:.6}", i, expected[i], out[i], (expected[i] - out[i]).abs());
    }
}

/// Decoder Layer 전체를 IR 표시대로 실행하고 최종 출력과 중간 출력 13곳을 측정값으로 남긴다 (판정은 Python).
pub async fn run_block(ctx: &mut Device, sc: &Scale) {
    let (c, ix, p) = (&sc.cfg, &sc.idx, sc.prefix);
    let t0 = std::time::Instant::now();
    let x = read_f32(&format!("data/{p}_x.bin"));     // f32 입력 (행렬 곱 입력은 커널 안에서 bf16으로 올라감)
    let m = |name: &str| format!("{p}_{name}");
    let n1 = rmsnorm(ctx, c, &x, &read_norm(&format!("{p}_input_norm"), c.dim), &ix.rms1).await;
    report_measure(&m("normed1"), &stage(p, "normed1"), &n1);
    let a = attention(ctx, sc, &n1).await;
    report_measure(&m("softmax"), &stage(p, "softmax"), &a.p);
    report_measure(&m("q"), &stage(p, "q"), &a.q);
    report_measure(&m("k"), &stage(p, "k"), &a.k);
    report_measure(&m("v"), &stage(p, "v"), &a.v);
    report_measure(&m("attn"), &stage(p, "attn"), &a.attn);
    report_measure(&m("o"), &stage(p, "o"), &a.o);
    let h1 = residual(ctx, ix.res1, &x, &a.o).await;
    report_measure(&m("h1"), &stage(p, "h1"), &h1);
    let n2 = rmsnorm(ctx, c, &h1, &read_norm(&format!("{p}_post_attn_norm"), c.dim), &ix.rms2).await;
    report_measure(&m("normed2"), &stage(p, "normed2"), &n2);
    let (g, si, u, d) = ffn(ctx, sc, &n2).await;
    report_measure(&m("silu"), &stage(p, "silu"), &si);
    report_measure(&m("gate"), &stage(p, "gate"), &g);
    report_measure(&m("up"), &stage(p, "up"), &u);
    report_measure(&m("down"), &stage(p, "down"), &d);
    let out = residual(ctx, ix.res2, &h1, &d).await;
    let expected = read_f32(&format!("data/{p}_expected.bin"));
    report_measure(p, &expected, &out);
    summary(sc.title, t0, &expected, &out);
    println!("DONE: {p} (판정은 Python)");
}

/// Attention 패턴만 떼어 실행한다. 입력은 기준값의 RMSNorm #1 출력이라 앞 단계 오차가 섞이지 않는다.
pub async fn run_attn(ctx: &mut Device, sc: &Scale) {
    let p = sc.prefix;
    let t0 = std::time::Instant::now();
    let a = attention(ctx, sc, &stage(p, "normed1")).await;
    report_measure(&format!("{}_core", sc.attn), &stage(p, "attn"), &a.attn);
    let expected = stage(p, "o");
    report_measure(sc.attn, &expected, &a.o);
    summary(&format!("{} · Attention 패턴", sc.title), t0, &expected, &a.o);
    println!("DONE: {} (판정은 Python)", sc.attn);
}
