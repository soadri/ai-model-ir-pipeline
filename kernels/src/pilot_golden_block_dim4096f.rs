//! 실규모 Llama-3.1 8B Decoder Layer — NPU 특화 IR 표시대로 실행 (v0.10.0)
//!
//! v0.9.2까지는 행렬 곱만 NPU에서 실행하고 RMSNorm·RoPE·Softmax·SiLU·잔차 덧셈은 CPU에서 계산했다.
//! v0.10.0부터 IR 연산 53개를 모두 표시대로 실행한다: 계산은 NPU, 데이터 배치(transpose·broadcast)는
//! 커널 적재 시 배치. 연산별 실행 위치는 RNGD_EXEC로 남기고 Python이 IR 표시와 대조한다(exec_trace).
//! 기준 데이터: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델, seed 42, 인과 마스크).
use furiosa_opt_std::prelude::*;
use rngd_tcp_kernel_dev::kernel::gemm_m16_k1024_kernel::gemm_m16_k1024_kernel;
use rngd_tcp_kernel_dev::llama_npu::{attention, ffn, read_f32, read_norm, residual, rmsnorm, FULL, RESIDUAL1, RESIDUAL2, RMS1, RMS2};
use rngd_tcp_kernel_dev::npu::{ALL_LAUNCHES, GEMM_LAUNCHES};
use rngd_tcp_kernel_dev::report_measure;

#[tokio::main]
async fn main() { println!("Llama-3.1 8B Decoder Layer (dim 4096) — IR 표시대로 NPU 실행"); }

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[tokio::test]
    async fn block_dim4096f_end_to_end() {
        let c = FULL;
        let p = "block_dim4096f";
        let mut ctx = Device::new(gemm_m16_k1024_kernel.topology()).unwrap();
        let t0 = std::time::Instant::now();
        let x = read_f32(&format!("data/{p}_x.bin"));     // f32 입력 (행렬 곱 입력은 커널 안에서 bf16으로 올라감)

        let n1 = rmsnorm(&mut ctx, &c, &x, &read_norm(&format!("{p}_input_norm"), c.dim), &RMS1).await;
        report_measure("block_dim4096f_normed1", &read_f32(&format!("data/{p}_stage_normed1.bin")), &n1);
        let a = attention(&mut ctx, &c, &n1).await;
        report_measure("block_dim4096f_softmax", &read_f32(&format!("data/{p}_stage_softmax.bin")), &a.p);
        report_measure("block_dim4096f_q", &read_f32(&format!("data/{p}_stage_q.bin")), &a.q);
        report_measure("block_dim4096f_k", &read_f32(&format!("data/{p}_stage_k.bin")), &a.k);
        report_measure("block_dim4096f_v", &read_f32(&format!("data/{p}_stage_v.bin")), &a.v);
        report_measure("block_dim4096f_attn", &read_f32(&format!("data/{p}_stage_attn.bin")), &a.attn);
        report_measure("block_dim4096f_o", &read_f32(&format!("data/{p}_stage_o.bin")), &a.o);
        let h1 = residual(&mut ctx, RESIDUAL1, &x, &a.o).await;
        report_measure("block_dim4096f_h1", &read_f32(&format!("data/{p}_stage_h1.bin")), &h1);
        let n2 = rmsnorm(&mut ctx, &c, &h1, &read_norm(&format!("{p}_post_attn_norm"), c.dim), &RMS2).await;
        report_measure("block_dim4096f_normed2", &read_f32(&format!("data/{p}_stage_normed2.bin")), &n2);
        let (g, si, u, d) = ffn(&mut ctx, &c, &n2).await;
        report_measure("block_dim4096f_silu", &read_f32(&format!("data/{p}_stage_silu.bin")), &si);
        report_measure("block_dim4096f_gate", &read_f32(&format!("data/{p}_stage_gate.bin")), &g);
        report_measure("block_dim4096f_up", &read_f32(&format!("data/{p}_stage_up.bin")), &u);
        report_measure("block_dim4096f_down", &read_f32(&format!("data/{p}_stage_down.bin")), &d);
        let out = residual(&mut ctx, RESIDUAL2, &h1, &d).await;

        let expected = read_f32(&format!("data/{p}_expected.bin"));
        report_measure("block_dim4096f", &expected, &out);
        println!("\n=== Llama-3.1 8B Decoder Layer (dim 4096) — IR 표시대로 NPU 실행 ===");
        println!("  총 GEMM: {}회 (M=16, K=1024 타일 + 헤드별 QKᵀ·가중합)", GEMM_LAUNCHES.load(Relaxed));
        println!("  총 커널 실행: {}회", ALL_LAUNCHES.load(Relaxed));
        println!("  elapsed: {:.2}s", t0.elapsed().as_secs_f64());
        for i in 0..8 { println!("  [{}] exp={:.6} act={:.6} diff={:.6}", i, expected[i], out[i], (expected[i] - out[i]).abs()); }
        println!("DONE: block_dim4096f (판정은 Python)");
    }
}
