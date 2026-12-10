//! 시뮬레이터 확인 시험 (2026. 12. 10.) — CPU 대체 표시의 근거를 확인한다 (rngd_pipeline/exec_trace.py FALLBACK_REASONS)
//!
//!     cargo test --release --bin probe_sim -- --nocapture --test-threads=1
//!
//! 결과는 PROBE {json} 한 줄씩 출력한다. 시뮬레이터 버전이 바뀌면 다시 실행해 CPU 대체 사유가 여전히 맞는지 본다.
//! 2026-12-10 furiosa-opt 0.10: 행 단위 합·최댓값, negf(상수 −1 곱), K=1024 행렬 곱 통과. K=4096 행렬 곱은
//! TRF 용량 초과(262,144 > 65,536바이트, 현재 배치에서 K 상한 1024)로 실패함을 확인했다(시험 목록에서는 뺌).
use furiosa_opt_std::prelude::*;
use rngd_tcp_kernel_dev::to_bytes;

#[tokio::main]
async fn main() { println!("probe_sim: cargo test --release --bin probe_sim -- --nocapture --test-threads=1"); }

trait F64x { fn to_f64_x(&self) -> f64; }
impl F64x for bf16 { fn to_f64_x(&self) -> f64 { f32::from(*self) as f64 } }

fn report(name: &str, ok: bool, max_diff: f64, detail: &str) {
    println!("PROBE {{\"name\":\"{name}\",\"ok\":{ok},\"max_diff\":{max_diff:e},\"detail\":\"{detail}\"}}");
}

fn data(n: usize, seed: u64) -> Vec<f32> {
    // 결정적 의사 난수 (LCG), 범위 약 -3 ~ 3
    let mut s = seed;
    (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                     ((s >> 33) as f64 / (1u64 << 31) as f64 * 6.0 - 3.0) as f32 }).collect()
}

macro_rules! rows_reduce_test {
    ($test:ident, $module:ident, $kernel:ident, $label:expr, $is_max:expr) => {
        #[tokio::test]
        async fn $test() {
            use rngd_tcp_kernel_dev::kernel::$module::{R, A, $kernel};
            let (r, a) = (R::SIZE, A::SIZE);
            let x = data(r * a, 7);
            let expect: Vec<f64> = (0..r).map(|i| {
                let row = &x[i * a..(i + 1) * a];
                if $is_max { row.iter().fold(f64::MIN, |m, v| m.max(*v as f64)) }
                else { row.iter().map(|v| *v as f64).sum() }
            }).collect();
            let mut ctx = Device::new($kernel.topology()).unwrap();
            let x_hbm = HostTensor::<f32, m![R, A]>::from_buf(to_bytes(&x)).to_hbm(&mut ctx.pdma).await.unwrap();
            let out = launch($kernel, (&mut ctx, &x_hbm)).await.unwrap();
            let got2: Vec<f32> = out.to_host::<m![R, 1 # 2]>(&mut ctx.pdma).await.unwrap().into_vec();
            let got: Vec<f32> = got2.iter().step_by(2).cloned().collect();
            let md = expect.iter().zip(&got).map(|(e, g)| (e - *g as f64).abs()).fold(0.0, f64::max);
            let rm = expect.iter().map(|v| v.abs()).fold(0.0, f64::max);
            report($label, md / rm.max(1e-6) < 1e-4, md, &format!("rows={r} len={a} rel={:e}", md / rm.max(1e-6)));
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    rows_reduce_test!(reduce_rows_sum_4096, reduce_rows_sum_r8_a4096_kernel, reduce_rows_sum_r8_a4096_kernel, "reduce_sum rows 8x4096 (RMSNorm)", false);
    rows_reduce_test!(reduce_rows_max_8, reduce_rows_max_r256_a8_kernel, reduce_rows_max_r256_a8_kernel, "reduce_max rows 256x8 (Softmax)", true);
    rows_reduce_test!(reduce_rows_sum_8, reduce_rows_sum_r256_a8_kernel, reduce_rows_sum_r256_a8_kernel, "reduce_sum rows 256x8 (Softmax)", false);

    #[tokio::test]
    async fn negf_2048() {
        use rngd_tcp_kernel_dev::kernel::negf_kernel::{A, negf_kernel};
        let x = data(A::SIZE, 11);
        let mut ctx = Device::new(negf_kernel.topology()).unwrap();
        let x_hbm = HostTensor::<f32, m![A]>::from_buf(to_bytes(&x)).to_hbm(&mut ctx.pdma).await.unwrap();
        let out = launch(negf_kernel, (&mut ctx, &x_hbm)).await.unwrap();
        let got: Vec<f32> = out.to_host::<m![A]>(&mut ctx.pdma).await.unwrap().into_vec();
        let md = x.iter().zip(&got).map(|(a, g)| ((-a) as f64 - *g as f64).abs()).fold(0.0, f64::max);
        report("negf 2048 (RoPE rotate_half)", md == 0.0, md, "상수 -1 곱");
    }

    macro_rules! gemm_k_test {
        ($test:ident, $module:ident, $kernel:ident, $label:expr) => {
            #[tokio::test]
            async fn $test() {
                use rngd_tcp_kernel_dev::kernel::$module::{M, K, N, $kernel};
                
                let (m, k, n) = (M::SIZE, K::SIZE, N::SIZE);
                let a: Vec<bf16> = data(m * k, 21).iter().map(|v| bf16::from_f32(*v / 4.0)).collect();
                let b: Vec<bf16> = data(n * k, 22).iter().map(|v| bf16::from_f32(*v / 4.0)).collect();
                let mut exp = vec![0.0f64; m * n];
                for i in 0..m { for j in 0..n { let mut s = 0.0f64;
                    for t in 0..k { s += a[i*k+t].to_f64_x() * b[j*k+t].to_f64_x(); } exp[i*n+j] = s; } }
                let t0 = std::time::Instant::now();
                let mut ctx = Device::new($kernel.topology()).unwrap();
                let a_h = HostTensor::<bf16, m![M, K]>::from_buf(to_bytes(&a)).to_hbm(&mut ctx.pdma).await.unwrap();
                let b_h = HostTensor::<bf16, m![N, K]>::from_buf(to_bytes(&b)).to_hbm(&mut ctx.pdma).await.unwrap();
                let out = launch($kernel, (&mut ctx, &a_h, &b_h)).await.unwrap();
                let got: Vec<bf16> = out.to_host::<m![M, N]>(&mut ctx.pdma).await.unwrap().into_vec();
                let md = exp.iter().zip(&got).map(|(e, g)| (e - g.to_f64_x()).abs()).fold(0.0, f64::max);
                let rm = exp.iter().map(|v| v.abs()).fold(0.0, f64::max);
                report($label, md / rm < 0.01, md, &format!("M={m} K={k} N={n} rel={:e} {:.2}s", md / rm, t0.elapsed().as_secs_f64()));
            }
        };
    }
    gemm_k_test!(gemm_k1024, gemm_m16_k1024_kernel, gemm_m16_k1024_kernel, "gemm K=1024 (부분합 누적 없이)");

}
