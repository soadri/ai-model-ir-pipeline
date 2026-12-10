-- 변환 규칙 레지스트리: linalg 연산 → NPU dialect 연산 매핑 (ops 테이블)
BEGIN TRANSACTION;
CREATE TABLE ops (
                                            op_name         TEXT PRIMARY KEY,   -- 'add', 'rsqrt', 'batch_gemm', ...
                                            family          TEXT NOT NULL,       -- 'elementwise' | 'contraction'
                                            source_op       TEXT NOT NULL,       -- 'linalg.generic(arith.addf)'
                                            target_op       TEXT NOT NULL,       -- 'rngd.elementwise'
                                            dtype           TEXT NOT NULL,       -- 'f32' | 'bf16'
                                            tolerance       TEXT NOT NULL,       -- 표시용. tolerance_families의 값과 같아야 함 (CI 불변식 시험이 확인)
                                            experimental    INTEGER NOT NULL DEFAULT 0,  -- 0 or 1 (bool)
                                            status          TEXT NOT NULL DEFAULT 'done',  -- 'done' | 'wip' | 'broken'
                                            compares        TEXT,
                                            meaning_pass    TEXT,
                                            meaning_fail    TEXT,
                                            detail          TEXT
         );
INSERT INTO "ops" VALUES('add','elementwise','linalg.generic(arith.addf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 x + y','PyTorch 출력과 RNGD 시뮬레이터 출력이 오차 1e-4 이내로 일치.','두 출력이 오차 1e-4를 초과. 변환 규칙 또는 생성된 커널 코드 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_binary(AddF) → widen_concat');
INSERT INTO "ops" VALUES('sub','elementwise','linalg.generic(arith.subf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 x - y','PyTorch 출력과 RNGD 시뮬레이터 출력이 오차 1e-4 이내로 일치.','두 출력이 오차 1e-4를 초과. 변환 규칙 또는 생성된 커널 코드 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_binary(SubF) → widen_concat');
INSERT INTO "ops" VALUES('mul','elementwise','linalg.generic(arith.mulf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 x * y','PyTorch 출력과 RNGD 시뮬레이터 출력이 오차 1e-4 이내로 일치.','두 출력이 오차 1e-4를 초과. 변환 규칙 또는 생성된 커널 코드 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_binary(MulF) → widen_concat');
INSERT INTO "ops" VALUES('div','elementwise','linalg.generic(arith.divf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 x / y (분모는 0.5 이상으로 생성, 0 근처 회피)','PyTorch 출력과 RNGD 시뮬레이터 출력이 오차 1e-4 이내로 일치.','두 출력이 오차 1e-4를 초과. 변환 규칙 또는 생성된 커널 코드 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_binary(DivF) → widen_concat');
INSERT INTO "ops" VALUES('rsqrt','elementwise','linalg.generic(math.rsqrt)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 rsqrt(x) = 1/sqrt(x) (x는 0.5~1.5 범위로 생성, 정의역 보장)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. 하드웨어에 Rsqrt가 직접 없어 Sqrt+나누기 조합으로 구현했는데도 정확함을 확인.','오차가 허용 범위를 초과. Sqrt+1.0나누기 조합 로직 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_unary(Sqrt) → vector_fp_div_with_mode(Mode10, 1.0) → widen_concat. 단항(입력 텐서 1개) 연산을 처음 지원하는 케이스.');
INSERT INTO "ops" VALUES('sqrt','elementwise','linalg.generic(math.sqrt)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 sqrt(x) (x는 0.5~1.5 범위로 생성, 정의역 보장)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. FpUnaryOp::Sqrt 단독으로 구현.','오차가 허용 범위를 초과. Sqrt 커널 로직 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_unary(Sqrt) → widen_concat. rsqrt와 달리 역수 없이 Sqrt 단독.');
INSERT INTO "ops" VALUES('exp','elementwise','linalg.generic(math.exp)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 exp(x) (x는 -2~2 범위 정규분포)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. FpUnaryOp::Exp 단독으로 구현.','오차가 허용 범위를 초과. Exp 커널 로직 확인 필요.','생성된 커널 체인: narrow_split → vector_fp_unary(Exp) → widen_concat. sqrt와 동일한 구조.');
INSERT INTO "ops" VALUES('sigmoid','elementwise','linalg.generic(arith.negf+math.exp+arith.addf+arith.divf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 sigmoid(x) = 1/(1+exp(-x))','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. FpUnaryOp::Sigmoid 단독으로 구현. negf+exp+addf+divf 복합 패턴을 단일 하드웨어 op으로 대체.','오차가 허용 범위를 초과. Sigmoid 커널 로직 확인 필요.','SiLU(x) = x*sigmoid(x)의 sigmoid 부분. 복합 linalg.generic 블록을 FpUnaryOp::Sigmoid 단독으로 교체.');
INSERT INTO "ops" VALUES('tanh','elementwise','linalg.generic(math.tanh)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 tanh(x)','FpUnaryOp::Tanh 단독 구현 — PASS','오차 초과','sqrt/exp와 동일한 단항 unary 패턴');
INSERT INTO "ops" VALUES('sin','elementwise','linalg.generic(math.sin)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 sin(x)','FpUnaryOp::Sin 단독 구현 — PASS','오차 초과','sqrt/exp와 동일한 단항 unary 패턴');
INSERT INTO "ops" VALUES('cos','elementwise','linalg.generic(math.cos)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 cos(x)','FpUnaryOp::Cos 단독 구현 — PASS','오차 초과','sqrt/exp와 동일한 단항 unary 패턴');
INSERT INTO "ops" VALUES('pow2','elementwise','linalg.generic(math.powf, 지수=2.0)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch가 계산한 x^2 (지수가 정확히 2.0인지 IR에서 실제 값 검증 후 매치)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. 하드웨어에 Pow가 직접 없어 MulF(x,x)로 구현했는데도 정확함을 확인.','오차가 허용 범위를 초과. 자기 자신을 VRF로 적재하는 로직 확인 필요.','생성된 커널: 같은 입력을 메인 스트림 + VRF로 두 번 적재 → vector_fp_binary(MulF, self_vrf). RMSNorm의 variance=mean(x^2) 계산에 필요한 첫 조각.');
INSERT INTO "ops" VALUES('batch_gemm','contraction','linalg.batch_matmul','rngd.batch_gemm','bf16','rel<=5%, 분모 하한 0.01 (contraction)',0,'done','bf16 양자화 입력 기준 PyTorch 계산값 (원본 f32 결과 아님)','bf16 양자화 입력 기준, PyTorch 계산값과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. 잔차는 bf16 반올림 범위.','오차가 bf16 반올림 범위를 초과. 행렬곱 커널 로직 결함 가능성.','생성된 커널: TRF 적재 → contract_outer → contract_packet → contract_time → contract_lane');
INSERT INTO "ops" VALUES('gemm','contraction','linalg.matmul','rngd.gemm','bf16','rel<=5%, 분모 하한 0.01 (contraction)',0,'done','bf16 양자화 입력 기준 PyTorch 계산값 (원본 f32 결과 아님)','bf16 양자화 입력 기준, PyTorch 계산값과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. 잔차는 bf16 반올림 범위.','오차가 bf16 반올림 범위를 초과. 행렬곱 커널 로직 결함 가능성.','batch_gemm과 동일 커널 구조를 V=1로 재사용 (TRF 적재 → contract_outer/packet/time/lane)');
INSERT INTO "ops" VALUES('dot_product','contraction','linalg.dot','rngd.dot_product','bf16','rel<=5%, 분모 하한 0.01 (contraction)',0,'done','bf16 양자화 입력 기준 PyTorch 계산값 (원본 f32 결과 아님)','bf16 양자화 입력 기준, PyTorch 계산값과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. 잔차는 bf16 반올림 범위.','오차가 bf16 반올림 범위를 초과. 내적 커널 로직 결함 가능성.','batch_gemm과는 별도의 전용 커널 구조 사용 (M=1,N=1 degenerate case가 하드웨어 제약(Time::SIZE가 Lane::SIZE(8)로 안 나눠짐)에 걸려 재사용 불가). 고정 2048 버퍼 + 벡터 전체 reduction 방식.');
INSERT INTO "ops" VALUES('gemv','contraction','linalg.matvec','rngd.gemv','bf16','rel<=5%, 분모 하한 0.01 (contraction)',0,'done','PyTorch torch.mv(A, x) — A:[256,2048] bf16, x:[2048] bf16','gemv_kernel.rs 구조(Contraction Engine) 그대로 재사용. PASS','오차 초과. gemv 커널 로직 확인 필요.','I=256, J=2048. dot_product와 동일한 Contraction Engine 패턴. linalg.matvec → rngd.gemv.');
INSERT INTO "ops" VALUES('log','elementwise','linalg.generic(math.log)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch torch.log(x.abs().clamp(min=1e-6)) — [A=2048] f32','FpUnaryOp::Log 사용. 입력은 양수(abs+clamp) 필수. PASS','NaN 발생 시 입력에 음수 포함 — abs().clamp(min=1e-6) 적용 필요.','log(x): x > 0 필수. 음수 입력 시 NaN. e2e_pipeline.py에서 clamp 패턴 감지 필요.');
INSERT INTO "ops" VALUES('gelu','elementwise','linalg.generic(divf+erf+addf+mulf+mulf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch nn.GELU()가 계산한 gelu(x) = x·0.5·(1+erf(x/√2)) (PyTorch 기본, erf 방식)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. x/√2 → erf → +1 → ×0.5 → ×x 블록 전체를 rngd.elementwise(gelu) 하나로 대체하고, 벡터 엔진 1패스로 계산.','오차가 허용 범위를 초과. 판별 조건(연산 순서·상수 √2, 1, 0.5·같은 x를 다시 곱함)과 커널의 ALU 배정 확인 필요.','생성된 커널 체인: narrow_split → stash(x) → MulF(Mul0, 1/√2) → Erf(Fpu) → FmaF(×0.5+0.5) → MulF(Mul1, x) → widen_concat. 한 패스에서 ALU마다 한 번만 쓸 수 있어 +1과 ×0.5를 FMA 하나로 합침. 2048개 시험에서 PyTorch 대비 최대 절대 오차 9.5e-7. tanh 근사 GELU는 고정한 torch-mlir 버전에서 linalg로 내려가지 않아 대상 아님.');
INSERT INTO "ops" VALUES('relu','elementwise','linalg.generic(cmpf+select)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch nn.ReLU() / F.relu / torch.clamp(min=0)가 계산한 relu(x) = max(x, 0)','PyTorch 출력과 RNGD 시뮬레이터 출력이 허용 오차 이내로 일치. cmpf(x, 0) → select 블록 전체를 rngd.elementwise(relu) 하나로 대체하고, Clip ALU의 max(x, 0) 하나로 계산.','오차가 허용 범위를 초과. 판별 조건(비교 방향·상수 0·고르는 값이 같은 x와 0)과 커널의 Clip 연산 확인 필요.','생성된 커널 체인: init → intra_slice_tag → vector_clip(ClipBinaryOpF32::Max, 0.0) → final. 8-way 모드에서 Clip ALU 하나만 써 실수 ALU를 쓰지 않음. 2048개 시험(0·-0·±1e-30 경계 값 포함)에서 PyTorch와 오차 0. 비교 방향은 cmpf의 predicate 속성으로 읽음(재작성 중 IR 출력 표기가 바뀌어도 같음).');
INSERT INTO "ops" VALUES('silu','elementwise','linalg.generic(sigmoid+mul)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','PyTorch F.silu(x) — [A=2048] f32','stash에 x 저장 → FpUnaryOp::Sigmoid → MulF(Stash). PASS','오차 초과 시 sigmoid 정밀도 확인 필요.','SiLU(x) = x * sigmoid(x). stash × mainstream 패턴으로 구현.');
INSERT INTO "ops" VALUES('transpose','layout','linalg.generic(identity, 축 순서가 바뀐 indexing map)','rngd.transpose','f32','오차 0 (layout)',0,'done','PyTorch x.t() — [M=2, N=8] f32','Transpose Engine 직접 사용. Slice=1 고정, Time=M, Packet=N으로 처리. PASS','오차 초과 또는 shape 불일치.','verify_transpose::<f32, B, C#8, C, B#8> 패턴 (M=B=2, N=C=8). commit 후 DmTensor[N,M] → to_hbm.');
INSERT INTO "ops" VALUES('reduce_sum','reduce','linalg.generic (reduction+addf)','rngd.reduce(op="sum")','f32','rel<=1%, 분모 하한 0.001 (reduce)',0,'done','reduction 축 합산값 기준 PyTorch 계산값','reduce_sum이 PyTorch 기준값과 일치. 트리 우회(elementwise add ×4) 또는 vector_inter_slice_reduce로 실행.','reduce_sum 결과 불일치. 트리 구조 또는 누적 순서 확인 필요.','IR: iterator_types에 reduction 포함 + body arith.addf 감지. 커널: vector_inter_slice_reduce 공식 API는 Unconsumed Padding(A%8) 에러로 사용 불가. 우회 구현: pilot_golden_add_a8_kernel을 4단계 트리 구조로 반복 — add([a0..a3],[a4..a7]) → add([s0,s1],[s2,s3]) → add([t0],[t1]). 생성된 커널 체인: narrow_split → vector_fp_binary(AddF) → widen_concat (×4단계). 오차 0 검증 완료. 1 flit = 32bytes = f32×8, A<8 커널 불가 제약.');
INSERT INTO "ops" VALUES('reduce_max','reduce','linalg.generic (reduction+maximumf)','rngd.reduce(op="max")','f32','rel<=1%, 분모 하한 0.001 (reduce)',0,'done','reduction 축 최대값 기준 PyTorch 계산값','reduce_max가 PyTorch 기준값과 일치. Softmax 수치 안정성용.','reduce_max 결과 불일치.','IR: iterator_types에 reduction 포함 + body arith.maximumf/maxf 감지. Softmax 수치 안정성용 max(scores) 연산. 커널: reduce_sum과 동일한 트리 우회 구조 적용 가능 — vector_fp_binary(MaxF)를 4단계 트리로 반복. 생성된 커널 체인: narrow_split → vector_fp_binary(MaxF) → widen_concat (×4단계).');
INSERT INTO "ops" VALUES('broadcast','layout','linalg.generic(identity, 상수 축이 있는 indexing map)','rngd.broadcast','f32','오차 0 (layout)',0,'done','데이터 복사 없이 indexing_maps만 변경','broadcast 변환 성공. 실제 계산 없이 메타데이터만 변경.','broadcast 변환 실패.','IR: identity body(linalg.yield %arg1) + 입력 indexing map에 상수 축(0)이 있거나 축이 적음 (v0.1.2부터 shape이 아닌 indexing map으로 판별, 늘어난 축은 broadcast_dims 속성에 기록). 2nd pass에서 변환 (1st pass contraction chain 흡수 이후 실행, 순서 중요). vISA: DM(Data Mover) 주소 매핑 변경으로 처리. 실제 데이터 복사 불필요 — broadcast 축에서 동일 HBM 주소를 반복 읽기. 발생 위치: RMSNorm rsqrt 결과 broadcast [1,8,64]→[1,8,64] (indexing_maps만 변경).');
INSERT INTO "ops" VALUES('negf','elementwise','arith.negf / linalg.generic(arith.negf)','rngd.elementwise(negf)','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done','f32 부호 반전 기준 PyTorch 계산값','부호 반전이 PyTorch 기준값과 일치.','부호 반전 불일치.','RoPE rotate_half의 -x2 연산. arith.negf 단독 또는 linalg.generic(negf body) 형태로 출현. mul(-1.0) 또는 fp_unary(Neg)로 NPU 실행 가능.');
INSERT INTO "ops" VALUES('erf','elementwise','linalg.generic(math.erf)','rngd.elementwise','f32','rel<=0.1%, 분모 하한 0.001 (elementwise)',0,'done',NULL,NULL,NULL,NULL);

-- ─────────────────────────────────────────────────────────────────────────────
-- 판정 기준 (v0.8.0, 2차 자체 점검 F-06·F-14 조치)
-- Level 3 판정(rngd_pipeline/tolerance_policy.py)은 아래 두 표만 읽는다. 커널은 측정값만 출력한다.
--   통과 조건: max_diff / max(ref_max, ref_floor) <= rel_tol   (ref_max: 기대값 전체의 최대 절댓값)
--   ref_floor는 기준 최대값이 0에 가까울 때만 작용하는 분모 하한이다. 절대·상대 중 하나만 만족하면
--   통과하는 방식(OR)은 두지 않는다. rel_tol = 0이면 오차가 정확히 0이어야 한다.
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE tolerance_families (
                                            family          TEXT PRIMARY KEY,   -- ops.family와 같은 값
                                            rel_tol         REAL NOT NULL,      -- 상대 허용 오차 (0.05 = 5%)
                                            ref_floor       REAL NOT NULL,      -- 분모 하한
                                            basis           TEXT NOT NULL       -- 근거
         );
INSERT INTO "tolerance_families" VALUES('elementwise',0.001,0.001,'f32 원소 단위 연산. 커널이 f32로 실행되어 실측 오차가 상대 1e-7 수준이므로 0.1%로 둔다(v0.8.2, 2차 점검 F-31: 1% 기준은 1% 안팎의 상수 오류를 놓침)');
INSERT INTO "tolerance_families" VALUES('reduce',0.01,0.001,'축소 연산. f32 누적 기준');
INSERT INTO "tolerance_families" VALUES('contraction',0.05,0.01,'bf16 행렬 곱과 이를 포함한 모듈(FFN, Attention, Decoder Layer). K축 누적 반올림 오차를 허용');
INSERT INTO "tolerance_families" VALUES('layout',0.0,0.0,'데이터 이동만 하므로 오차 0');

CREATE TABLE judgment_targets (
                                            target          TEXT PRIMARY KEY,   -- 커널 측정 이름 (report_measure의 name)
                                            module          TEXT NOT NULL,      -- 표시용 모듈
                                            family          TEXT NOT NULL REFERENCES tolerance_families(family),
                                            kernel_bin      TEXT NOT NULL,      -- 실행하는 커널
                                            data_globs      TEXT,               -- 기준 데이터 체크섬 대상 (data/ 기준 경로 패턴, 쉼표 구분). NULL = 실행 시 주입 데이터
                                            note            TEXT                -- 시험 데이터 형태 (결과에 함께 표시)
         );
INSERT INTO "judgment_targets" VALUES('rmsnorm_e2e','RMSNorm','elementwise','pilot_golden_rmsnorm_e2e','../src/reference_data_golden_rmsnorm_e2e.rs','기본 규모 — 커널 기준 데이터: 벡터 16개');
INSERT INTO "judgment_targets" VALUES('ffn_e2e','FFN','contraction','pilot_golden_ffn_e2e','ffn_e2e_*.bin','기본 규모 — 커널 규모의 합성 데이터: 512토큰 × 64 (gemm M=512·K=64·N=512), dim 16 모델 텐서 아님');
INSERT INTO "judgment_targets" VALUES('attn_e2e','Attention','contraction','pilot_golden_attn_e2e','attn_e2e_*.bin','기본 규모 — 커널 규모의 합성 데이터: 512토큰 × 64, 단일 헤드 d=512, dim 16 모델 텐서 아님');
INSERT INTO "judgment_targets" VALUES('block_e2e','Full Block','contraction','pilot_golden_block_e2e','block_e2e_*.bin','기본 규모 — 커널 규모의 합성 데이터: 512토큰 × 64, dim 16 모델 텐서 아님');
INSERT INTO "judgment_targets" VALUES('rmsnorm_dim64','RMSNorm','elementwise','pilot_golden_rmsnorm_dim64','../src/reference_data_rmsnorm_dim64.rs','중간 규모 — 커널 기준 데이터: 벡터 64개');
INSERT INTO "judgment_targets" VALUES('ffn_dim64','FFN','contraction','pilot_golden_ffn_dim64','ffn_dim64_*.bin','중간 규모 — 커널 규모의 합성 데이터: 512 × 512 (K 분할 gemm), dim 64 모델 텐서 아님');
INSERT INTO "judgment_targets" VALUES('attn_dim64','Attention','contraction','pilot_golden_attn_dim64','attn_dim64_*.bin','중간 규모 — dim 64 GQA 모델 구성 (seq 8 × dim 64, 헤드 8, KV 헤드 2)');
INSERT INTO "judgment_targets" VALUES('block_dim64','Full Block','contraction','pilot_golden_block_dim64','block_dim64_*.bin','중간 규모 — dim 64 GQA Decoder Layer 구성 (seq 8 × dim 64)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f','Full Decoder Layer','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 — Llama-3.1 8B Decoder Layer 구성 (seq 8 × dim 4096, RoPE·인과 마스크), IR 변환과 같은 모델(seed 42)에서 생성, 운영판 데이터');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_normed1','Full Decoder Layer · RMSNorm #1 출력','elementwise','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_q','Full Decoder Layer · q 프로젝션','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_k','Full Decoder Layer · k 프로젝션','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 1024] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_v','Full Decoder Layer · v 프로젝션','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 1024] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_softmax','Full Decoder Layer · Softmax 출력','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [32, 8, 8] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_attn','Full Decoder Layer · Attention 출력 (출력 프로젝션 전)','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_o','Full Decoder Layer · 출력 프로젝션','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_h1','Full Decoder Layer · 잔차 연결 #1 출력','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_normed2','Full Decoder Layer · RMSNorm #2 출력','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_gate','Full Decoder Layer · FFN gate','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 14336] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_silu','Full Decoder Layer · SiLU 출력','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 14336] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_up','Full Decoder Layer · FFN up','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 14336] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('block_dim4096f_down','Full Decoder Layer · FFN down','contraction','pilot_golden_block_dim4096f','block_dim4096f_*.bin','실규모 중간 출력 [8, 4096] — 기준: kernels/tools/gen_dim4096f_data.py (IR 변환과 같은 모델의 PyTorch 실행값)');
INSERT INTO "judgment_targets" VALUES('attn_dim4096','Attention 패턴 (실규모)','contraction','pilot_golden_attn_dim4096','block_dim4096f_*.bin','실규모 Attention 패턴 단위 — 입력: 기준값의 RMSNorm #1 출력, 출력: 출력 프로젝션 [8, 4096], IR 연산 31개를 표시대로 실행');
INSERT INTO "judgment_targets" VALUES('attn_dim4096_core','Attention 패턴 (실규모) · 출력 프로젝션 전','contraction','pilot_golden_attn_dim4096','block_dim4096f_*.bin','실규모 Attention 패턴 단위 중간 출력 [8, 4096]');
INSERT INTO "judgment_targets" VALUES('gemm','Linear','contraction','pilot_golden_ffn_gate',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('gelu','GELU','elementwise','custom_verify_gelu',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('relu','ReLU','elementwise','custom_verify_relu',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('silu','SiLU','elementwise','custom_verify_silu',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('pow2','RMSNorm (pow2)','elementwise','custom_verify_elementwise',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('rsqrt','RMSNorm (rsqrt)','elementwise','custom_verify_elementwise',NULL,'사용자 모델 (입력 주입)');
INSERT INTO "judgment_targets" VALUES('xnorm','RMSNorm (x·rsqrt)','elementwise','custom_verify_elementwise',NULL,'사용자 모델 (입력 주입)');
COMMIT;
