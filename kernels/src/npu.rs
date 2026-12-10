//! NPU 실행 함수 (v0.10.0) — 검증 커널이 NPU 특화 IR 연산을 표시대로 NPU 시뮬레이터에서 실행하도록 한다.
//!
//! 원칙: IR이 NPU로 표시한 계산은 모두 vISA 커널로 실행한다. 호스트(CPU)가 하는 일은 커널 입력을
//! HBM에 올릴 때의 데이터 배치(타일 나누기, 0 채움, 행·열 펼치기, 축 순서 바꾸기)와 상수 준비(가중치,
//! RoPE의 cos·sin, 마스크)뿐이다. 계산(덧셈 포함)은 호스트에서 하지 않는다.
//! 각 함수는 커널을 몇 번 실행했는지 돌려주며, 호출하는 쪽이 report_exec로 실행 기록을 남긴다.

use furiosa_opt_std::prelude::*;

use crate::kernel::gemm_m16_k1024_kernel::{gemm_m16_k1024_kernel, K as K1024, M as M1024, N as N1024};
use crate::kernel::gemm_m16_k256_kernel::{gemm_m16_k256_kernel, K as K256, M as M256, N as N256};
use crate::kernel::negf_kernel::{negf_kernel, A as ANEG};
use crate::kernel::pilot_e2e_add_kernel::{pilot_e2e_add_kernel, A as AADD};
use crate::kernel::pilot_e2e_div_kernel::{pilot_e2e_div_kernel, A as ADIV};
use crate::kernel::pilot_e2e_exp_kernel::{pilot_e2e_exp_kernel, A as AEXP};
use crate::kernel::pilot_e2e_mul_kernel::{pilot_e2e_mul_kernel, A as AMUL};
use crate::kernel::pilot_e2e_pow2_kernel::{pilot_e2e_pow2_kernel, A as APOW};
use crate::kernel::pilot_e2e_rsqrt_kernel::{pilot_e2e_rsqrt_kernel, A as ARSQ};
use crate::kernel::pilot_e2e_sigmoid_kernel::{pilot_e2e_sigmoid_kernel, A as ASIG};
use crate::kernel::pilot_e2e_sub_kernel::{pilot_e2e_sub_kernel, A as ASUB};
use crate::kernel::reduce_rows_max_r256_a8_kernel::{reduce_rows_max_r256_a8_kernel, A as AMX8, R as RMX8};
use crate::kernel::reduce_rows_sum_r256_a8_kernel::{reduce_rows_sum_r256_a8_kernel, A as ASM8, R as RSM8};
use crate::kernel::reduce_rows_sum_r8_a4096_kernel::{reduce_rows_sum_r8_a4096_kernel, A as ASM4K, R as RSM4K};
use crate::to_bytes;

/// 커널 실행 횟수 (행렬 곱, 전체). 검증 결과 화면의 「GEMM n회」와 실행 시간 해석에 쓴다.
pub static GEMM_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static ALL_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn count(gemm: bool, n: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    ALL_LAUNCHES.fetch_add(n, Relaxed);
    if gemm { GEMM_LAUNCHES.fetch_add(n, Relaxed); }
}

/// elementwise 커널 한 번에 처리하는 원소 수 (pilot_e2e_* 커널의 축 A)
pub const EW: usize = 2048;

#[derive(Clone, Copy, Debug)]
pub enum Bin { Add, Sub, Mul, Div }
#[derive(Clone, Copy, Debug)]
pub enum Un { Exp, Rsqrt, Pow2, Sigmoid, Neg }
#[derive(Clone, Copy, Debug)]
pub enum Red { Sum, Max }

impl Bin {
    pub fn kernel(self) -> &'static str {
        match self { Bin::Add => "pilot_e2e_add", Bin::Sub => "pilot_e2e_sub", Bin::Mul => "pilot_e2e_mul", Bin::Div => "pilot_e2e_div" }
    }
}
impl Un {
    pub fn kernel(self) -> &'static str {
        match self { Un::Exp => "pilot_e2e_exp", Un::Rsqrt => "pilot_e2e_rsqrt", Un::Pow2 => "pilot_e2e_pow2",
                     Un::Sigmoid => "pilot_e2e_sigmoid", Un::Neg => "negf" }
    }
}

fn chunk(v: &[f32], i: usize, pad: f32) -> Vec<f32> {
    let mut c = vec![pad; EW];
    let s = i * EW;
    let e = (s + EW).min(v.len());
    c[..e - s].copy_from_slice(&v[s..e]);
    c
}

macro_rules! hbm1 {
    ($ctx:expr, $ax:ty, $v:expr) => {
        HostTensor::<f32, m![$ax]>::from_buf(to_bytes(&$v)).to_hbm(&mut $ctx.pdma).await.unwrap()
    };
}

/// 같은 길이 두 벡터의 원소별 연산. 길이는 2,048개 단위로 나눠 실행한다(마지막 조각은 채워서 실행 후 버림).
/// 나눗셈의 채움 값은 1로 두어 NaN이 생기지 않게 한다.
pub async fn ew_bin(ctx: &mut Device, op: Bin, a: &[f32], b: &[f32]) -> (Vec<f32>, usize) {
    assert_eq!(a.len(), b.len(), "ew_bin: 길이가 다름 ({} vs {})", a.len(), b.len());
    let n = (a.len() + EW - 1) / EW;
    let mut out = Vec::with_capacity(n * EW);
    for i in 0..n {
        let (ca, cb) = (chunk(a, i, 0.0), chunk(b, i, if matches!(op, Bin::Div) { 1.0 } else { 0.0 }));
        let r: Vec<f32> = match op {
            Bin::Add => { let (x, y) = (hbm1!(ctx, AADD, ca), hbm1!(ctx, AADD, cb));
                          launch(pilot_e2e_add_kernel, (&mut *ctx, &x, &y)).await.unwrap().to_host::<m![AADD]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Bin::Sub => { let (x, y) = (hbm1!(ctx, ASUB, ca), hbm1!(ctx, ASUB, cb));
                          launch(pilot_e2e_sub_kernel, (&mut *ctx, &x, &y)).await.unwrap().to_host::<m![ASUB]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Bin::Mul => { let (x, y) = (hbm1!(ctx, AMUL, ca), hbm1!(ctx, AMUL, cb));
                          launch(pilot_e2e_mul_kernel, (&mut *ctx, &x, &y)).await.unwrap().to_host::<m![AMUL]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Bin::Div => { let (x, y) = (hbm1!(ctx, ADIV, ca), hbm1!(ctx, ADIV, cb));
                          launch(pilot_e2e_div_kernel, (&mut *ctx, &x, &y)).await.unwrap().to_host::<m![ADIV]>(&mut ctx.pdma).await.unwrap().into_vec() }
        };
        out.extend_from_slice(&r);
    }
    out.truncate(a.len());
    count(false, n);
    (out, n)
}

/// 단항 연산 (2,048개 단위)
pub async fn ew_un(ctx: &mut Device, op: Un, a: &[f32]) -> (Vec<f32>, usize) {
    let n = (a.len() + EW - 1) / EW;
    let mut out = Vec::with_capacity(n * EW);
    for i in 0..n {
        let pad = if matches!(op, Un::Rsqrt) { 1.0 } else { 0.0 };
        let c = chunk(a, i, pad);
        let r: Vec<f32> = match op {
            Un::Exp => { let x = hbm1!(ctx, AEXP, c); launch(pilot_e2e_exp_kernel, (&mut *ctx, &x)).await.unwrap().to_host::<m![AEXP]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Un::Rsqrt => { let x = hbm1!(ctx, ARSQ, c); launch(pilot_e2e_rsqrt_kernel, (&mut *ctx, &x)).await.unwrap().to_host::<m![ARSQ]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Un::Pow2 => { let x = hbm1!(ctx, APOW, c); launch(pilot_e2e_pow2_kernel, (&mut *ctx, &x)).await.unwrap().to_host::<m![APOW]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Un::Sigmoid => { let x = hbm1!(ctx, ASIG, c); launch(pilot_e2e_sigmoid_kernel, (&mut *ctx, &x)).await.unwrap().to_host::<m![ASIG]>(&mut ctx.pdma).await.unwrap().into_vec() }
            Un::Neg => { let x = hbm1!(ctx, ANEG, c); launch(negf_kernel, (&mut *ctx, &x)).await.unwrap().to_host::<m![ANEG]>(&mut ctx.pdma).await.unwrap().into_vec() }
        };
        out.extend_from_slice(&r);
    }
    out.truncate(a.len());
    count(false, n);
    (out, n)
}

/// 행 단위 축소 [rows, len] → [rows]. 커널 크기가 정해져 있어, 작은 입력은 커널 크기에 맞춰 채워서 실행한다
/// (적재 시 배치): 합은 0, 최댓값은 f32 최솟값으로 채우며 채운 행의 결과는 버린다.
///   rows ≤ 8, len ≤ 4096 → reduce_rows_sum_r8_a4096 (RMSNorm 합)
///   rows ≤ 256, len ≤ 8  → reduce_rows_{sum,max}_r256_a8 (Softmax 합·최댓값)
pub async fn reduce_rows(ctx: &mut Device, op: Red, x: &[f32], rows: usize, len: usize) -> (Vec<f32>, usize, &'static str) {
    assert_eq!(x.len(), rows * len);
    let pad_v = if matches!(op, Red::Max) { f32::MIN } else { 0.0 };
    let pad = |pr: usize, pl: usize| -> Vec<f32> {
        let mut v = vec![pad_v; pr * pl];
        for r in 0..rows { v[r * pl..r * pl + len].copy_from_slice(&x[r * len..(r + 1) * len]); }
        v
    };
    let (out2, name): (Vec<f32>, &'static str) = match op {
        Red::Sum if rows <= RSM4K::SIZE && len <= ASM4K::SIZE && len > 8 => {
            let h = HostTensor::<f32, m![RSM4K, ASM4K]>::from_buf(to_bytes(&pad(RSM4K::SIZE, ASM4K::SIZE))).to_hbm(&mut ctx.pdma).await.unwrap();
            (launch(reduce_rows_sum_r8_a4096_kernel, (&mut *ctx, &h)).await.unwrap()
                .to_host::<m![RSM4K, 1 # 2]>(&mut ctx.pdma).await.unwrap().into_vec(), "reduce_rows_sum_r8_a4096")
        }
        Red::Sum if rows <= RSM8::SIZE && len <= ASM8::SIZE => {
            let h = HostTensor::<f32, m![RSM8, ASM8]>::from_buf(to_bytes(&pad(RSM8::SIZE, ASM8::SIZE))).to_hbm(&mut ctx.pdma).await.unwrap();
            (launch(reduce_rows_sum_r256_a8_kernel, (&mut *ctx, &h)).await.unwrap()
                .to_host::<m![RSM8, 1 # 2]>(&mut ctx.pdma).await.unwrap().into_vec(), "reduce_rows_sum_r256_a8")
        }
        Red::Max if rows <= RMX8::SIZE && len <= AMX8::SIZE => {
            let h = HostTensor::<f32, m![RMX8, AMX8]>::from_buf(to_bytes(&pad(RMX8::SIZE, AMX8::SIZE))).to_hbm(&mut ctx.pdma).await.unwrap();
            (launch(reduce_rows_max_r256_a8_kernel, (&mut *ctx, &h)).await.unwrap()
                .to_host::<m![RMX8, 1 # 2]>(&mut ctx.pdma).await.unwrap().into_vec(), "reduce_rows_max_r256_a8")
        }
        _ => panic!("reduce_rows: {:?} [{}, {}] 크기의 커널이 없음", op, rows, len),
    };
    count(false, 1);
    (out2.iter().step_by(2).take(rows).cloned().collect(), 1, name)
}

fn pack_bf16(data: &[f32], rows: usize, cols: usize, pr: usize, pc: usize) -> Vec<u8> {
    let mut buf = vec![0u8; pr * pc * 2];
    for r in 0..rows.min(pr) {
        for c in 0..cols.min(pc) {
            let b = bf16::from_f32(data[r * cols + c]).to_bits().to_le_bytes();
            let i = (r * pc + c) * 2;
            buf[i] = b[0];
            buf[i + 1] = b[1];
        }
    }
    buf
}

/// 작은 행렬 곱 A[m, k] · B[n, k]ᵀ → [m, n] (m ≤ 16, k ≤ 256, n ≤ 512). 0 채움으로 gemm_m16_k256 한 번 실행.
/// QKᵀ·가중합(batch_gemm)을 헤드별로 실행할 때 쓴다. 입력은 bf16으로 올라간다.
pub async fn gemm_small(ctx: &mut Device, a: &[f32], b_nk: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert!(m <= 16 && k <= 256 && n <= 512);
    let ah = HostTensor::<bf16, m![M256, K256]>::from_buf(pack_bf16(a, m, k, 16, 256)).to_hbm(&mut ctx.pdma).await.unwrap();
    let bh = HostTensor::<bf16, m![N256, K256]>::from_buf(pack_bf16(b_nk, n, k, 512, 256)).to_hbm(&mut ctx.pdma).await.unwrap();
    let o: Vec<bf16> = launch(gemm_m16_k256_kernel, (&mut *ctx, &ah, &bh)).await.unwrap()
        .to_host::<m![M256, N256]>(&mut ctx.pdma).await.unwrap().into_vec();
    count(true, 1);
    let mut out = vec![0.0f32; m * n];
    for i in 0..m { for j in 0..n { out[i * n + j] = f32::from(o[i * 512 + j]); } }
    out
}

/// Linear: x[seq, k_in] · Wᵀ (W는 [n_out, k_in], 512 × 256 bf16 타일 파일). K를 1,024씩 나눠 gemm_m16_k1024로 곱하고,
/// 부분합은 NPU 덧셈 커널로 더한다(호스트 누적 없음). 돌려주는 값: (결과, 행렬 곱 실행 수, 덧셈 실행 수)
pub async fn linear(ctx: &mut Device, x: &[f32], seq: usize, k_in: usize, n_out: usize,
                    load_w_tile: &dyn Fn(usize, usize) -> Vec<u8>) -> (Vec<f32>, usize, usize) {
    const KC: usize = 1024;
    const FILE_K: usize = 256;
    // K가 1,024의 배수가 아니면(기본·중간 규모) 마지막 조각을 0으로 채운다. 가중치 파일은 256열 단위이며,
    // K를 넘는 파일 자리는 0으로 둔다 (적재 시 배치).
    let (kt, nt) = ((k_in + KC - 1) / KC, (n_out + 511) / 512);
    let file_tiles = (k_in + FILE_K - 1) / FILE_K;
    let (mut gemms, mut adds) = (0usize, 0usize);
    let mut result = vec![0.0f32; seq * n_out];
    for ni in 0..nt {
        let cols = 512.min(n_out - ni * 512);
        // 가중치 [512, 1024]: 256열 파일 4개를 행마다 이어 붙인다 (적재 시 배치)
        let mut acc: Option<Vec<f32>> = None;
        for ki in 0..kt {
            let mut w = vec![0u8; 512 * KC * 2];
            for f in 0..KC / FILE_K {
                if ki * (KC / FILE_K) + f >= file_tiles { break; }
                let tile = load_w_tile(ni, ki * (KC / FILE_K) + f);
                for r in 0..512 {
                    let dst = (r * KC + f * FILE_K) * 2;
                    w[dst..dst + FILE_K * 2].copy_from_slice(&tile[r * FILE_K * 2..(r + 1) * FILE_K * 2]);
                }
            }
            let mut xc = vec![0.0f32; seq * KC];
            let kc = KC.min(k_in - ki * KC);
            for s in 0..seq { xc[s * KC..s * KC + kc].copy_from_slice(&x[s * k_in + ki * KC..s * k_in + ki * KC + kc]); }
            let ah = HostTensor::<bf16, m![M1024, K1024]>::from_buf(pack_bf16(&xc, seq, KC, 16, KC)).to_hbm(&mut ctx.pdma).await.unwrap();
            let bh = HostTensor::<bf16, m![N1024, K1024]>::from_buf(w).to_hbm(&mut ctx.pdma).await.unwrap();
            let o: Vec<bf16> = launch(gemm_m16_k1024_kernel, (&mut *ctx, &ah, &bh)).await.unwrap()
                .to_host::<m![M1024, N1024]>(&mut ctx.pdma).await.unwrap().into_vec();
            gemms += 1;
            count(true, 1);
            let mut part = vec![0.0f32; seq * cols];
            for s in 0..seq { for c in 0..cols { part[s * cols + c] = f32::from(o[s * 512 + c]); } }
            acc = Some(match acc {
                None => part,
                Some(prev) => { let (sum, n) = ew_bin(ctx, Bin::Add, &prev, &part).await; adds += n; sum }
            });
        }
        let acc = acc.unwrap();
        for s in 0..seq { result[s * n_out + ni * 512..s * n_out + ni * 512 + cols].copy_from_slice(&acc[s * cols..(s + 1) * cols]); }
    }
    (result, gemms, adds)
}

/// 행마다 하나인 값 v[rows]를 [rows, cols]로 펼친다 (적재 시 배치)
pub fn expand_rows(v: &[f32], cols: usize) -> Vec<f32> {
    v.iter().flat_map(|x| std::iter::repeat(*x).take(cols)).collect()
}

/// 열 벡터 w[cols]를 [rows, cols]로 펼친다 (적재 시 배치)
pub fn expand_cols(w: &[f32], rows: usize) -> Vec<f32> {
    (0..rows).flat_map(|_| w.iter().cloned()).collect()
}
