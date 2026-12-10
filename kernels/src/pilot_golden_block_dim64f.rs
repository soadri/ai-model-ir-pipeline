//! 중간 규모 Llama Decoder Layer (dim 64, GQA) — NPU 특화 IR 표시대로 실행 (v0.11.0)
//!
//! NPU 특화 IR 연산 52개를 표시대로 실행한다: 계산은 NPU, 데이터 배치(transpose·broadcast)는 커널 적재 시 배치.
//! 연산별 실행 위치는 RNGD_EXEC로 남기고 Python이 IR 표시와 대조한다(rngd_pipeline/exec_trace.py).
//! 기준 데이터: kernels/tools/gen_decoder_data.py --scale sim_mid (IR 변환과 같은 모델, seed 42).
use furiosa_opt_std::prelude::*;
use rngd_tcp_kernel_dev::kernel::gemm_m16_k1024_kernel::gemm_m16_k1024_kernel;
use rngd_tcp_kernel_dev::llama_npu::{run_block, MID};

#[tokio::main]
async fn main() { println!("Llama Decoder Layer 중간 규모 (dim 64, GQA) — IR 표시대로 NPU 실행"); }

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn block_dim64f_end_to_end() {
        let mut ctx = Device::new(gemm_m16_k1024_kernel.topology()).unwrap();
        run_block(&mut ctx, &MID).await;
    }
}
