use furiosa_opt_std::prelude::*;
// 행 단위 축소. 행마다 slice 하나, slice 안에서 시간·패킷 축을 모두 축소(OutPacket 1 # 4)
axes![R = 8, A = 4096];

pub type Chip = m![1];
pub type Cluster = m![1 # 2];
pub type Slice = m![R # 256];

#[device(chip = 1)]
pub fn reduce_rows_sum_r8_a4096_kernel(
    ctx: &mut Device,
    input: &HbmTensor<f32, Chip, m![R, A]>,
) -> HbmTensor<f32, Chip, m![R, 1 # 2]> {
    let input_dm: DmTensor<f32, Chip, Cluster, Slice, m![A]> = input.to_dm(&mut ctx.tdma);
    let result = ctx
        .main
        .begin(input_dm.view())
        .fetch::<m![1], m![A]>()
        .collect::<m![A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![A / 8, A / 4 % 2], m![A % 4]>()
        .vector_intra_slice_reduce::<A, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit::<m![1 # 2]>();
    result.to_hbm(&mut ctx.tdma)
}
