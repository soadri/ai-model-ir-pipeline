//! 실규모 Attention 패턴 단위 검증 (v0.10.0)
//!
//! Decoder Layer에서 Attention 패턴(IR 연산 7~37, rngd.fusion "attention_0")만 떼어 실행한다.
//! 입력은 기준값의 RMSNorm #1 출력(stage_normed1)을 그대로 써서 앞 단계 오차가 섞이지 않게 하고,
//! 출력 프로젝션 결과를 기준값(stage_o)과 비교한다. 연산은 IR 표시대로 실행한다(실행 기록: RNGD_EXEC).
use furiosa_opt_std::prelude::*;
use rngd_tcp_kernel_dev::kernel::gemm_m16_k1024_kernel::gemm_m16_k1024_kernel;
use rngd_tcp_kernel_dev::llama_npu::{attention, read_f32, FULL};
use rngd_tcp_kernel_dev::npu::{ALL_LAUNCHES, GEMM_LAUNCHES};
use rngd_tcp_kernel_dev::report_measure;

#[tokio::main]
async fn main() { println!("Llama-3.1 8B Attention 패턴 (dim 4096) — IR 표시대로 NPU 실행"); }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[tokio::test]
    async fn attn_dim4096_pattern() {
        let c = FULL;
        let p = "block_dim4096f";
        let mut ctx = Device::new(gemm_m16_k1024_kernel.topology()).unwrap();
        let t0 = std::time::Instant::now();
        let normed = read_f32(&format!("data/{p}_stage_normed1.bin"));
        let a = attention(&mut ctx, &c, &normed).await;
        report_measure("attn_dim4096_core", &read_f32(&format!("data/{p}_stage_attn.bin")), &a.attn);
        let expected = read_f32(&format!("data/{p}_stage_o.bin"));
        report_measure("attn_dim4096", &expected, &a.o);
        println!("\n=== Attention 패턴 (dim 4096) ===");
        println!("  총 GEMM: {}회", GEMM_LAUNCHES.load(Relaxed));
        println!("  총 커널 실행: {}회", ALL_LAUNCHES.load(Relaxed));
        println!("  elapsed: {:.2}s", t0.elapsed().as_secs_f64());
        for i in 0..8 { println!("  [{}] exp={:.6} act={:.6} diff={:.6}", i, expected[i], a.o[i], (expected[i] - a.o[i]).abs()); }
        println!("DONE: attn_dim4096 (판정은 Python)");
    }
}
