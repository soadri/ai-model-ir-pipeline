#![allow(unexpected_cfgs)]
#![expect(clippy::type_complexity)] // Necessary for mapping expressions.
#![feature(register_tool)]
#![register_tool(furiosa_opt)]

pub mod kernel;

/// 측정값 출력 (v0.8.0, 2차 자체 점검 F-06·F-10 조치)
///
/// 커널은 통과·실패를 판정하지 않는다. 기대값과 실제값의 **모든 원소**를 비교해 측정값만
/// 한 줄(`RNGD_MEASURE {json}`)로 출력하고, 판정은 Python(`tolerance_policy.judge`)이
/// 변환 규칙 레지스트리의 허용 오차로 한 곳에서 한다. 기준 최대값(`ref_max`)은 기대값에서만
/// 계산하므로 실제값이 틀려도 분모가 따라 커지지 않는다.
pub fn report_measure(name: &str, expected: &[f32], actual: &[f32]) {
    let n = expected.len().min(actual.len());
    let mut max_diff = 0.0f32;
    let mut ref_max = 0.0f32;
    let mut nonfinite = 0usize;
    for i in 0..n {
        let (e, a) = (expected[i], actual[i]);
        if !e.is_finite() || !a.is_finite() {
            nonfinite += 1;
            continue;
        }
        let d = (a - e).abs();
        if d > max_diff {
            max_diff = d;
        }
        if e.abs() > ref_max {
            ref_max = e.abs();
        }
    }
    println!(
        "RNGD_MEASURE {{\"name\":\"{}\",\"n_expected\":{},\"n_actual\":{},\"n_compared\":{},\"nonfinite\":{},\"max_diff\":{:e},\"ref_max\":{:e}}}",
        name, expected.len(), actual.len(), n, nonfinite, max_diff, ref_max
    );
}

/// 0.6 migration helper: convert typed slice to Vec<u8>
pub fn to_bytes<T>(data: &[T]) -> Vec<u8> {
    unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            data.len() * std::mem::size_of::<T>(),
        )
    }.to_vec()
}
