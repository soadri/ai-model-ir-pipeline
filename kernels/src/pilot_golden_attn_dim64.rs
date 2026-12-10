//! 중간 규모 Attention 패턴 단위 검증 (v0.11.0)
//!
//! Decoder Layer에서 Attention 패턴(rngd.fusion "attention_0", IR 연산 30개)만 떼어 실행한다.
//! 입력은 기준값의 RMSNorm #1 출력을 그대로 써서 앞 단계 오차가 섞이지 않게 하고, 출력 프로젝션 전후를
//! 기준값과 비교한다. 연산은 IR 표시대로 실행한다(실행 기록: RNGD_EXEC).
use furiosa_opt_std::prelude::*;
use rngd_tcp_kernel_dev::kernel::gemm_m16_k1024_kernel::gemm_m16_k1024_kernel;
use rngd_tcp_kernel_dev::llama_npu::{run_attn, MID};

#[tokio::main]
async fn main() { println!("Llama Decoder Layer 중간 규모 (dim 64, GQA) · Attention 패턴 — IR 표시대로 NPU 실행"); }

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn attn_dim64_pattern() {
        let mut ctx = Device::new(gemm_m16_k1024_kernel.topology()).unwrap();
        run_attn(&mut ctx, &MID).await;
    }
}
