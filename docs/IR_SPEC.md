# NPU 특화 IR(RNGD Dialect) 명세

| 항목 | 내용 |
|:--|:--|
| 명세 버전 | 0.6 |
| 기준 구현 | 파이프라인 v0.10.0 (`rngd_pipeline/e2e_pipeline.py`의 `rewrite_to_rngd`, `insert_optimization_markers`) |
| 참조 해석기 | `rngd_pipeline/rngd_interp.py` — 이 명세대로 NPU 특화 IR을 실행 (Level 2.5) |
| 변환 규칙 | `registry/rngd_registry.sql` (26개 항목) |
| 작성 | 한국전자기술연구원(KETI) |

이 문서는 파이프라인이 표준 IR(MLIR linalg)에서 만들어 내는 NPU 특화 IR의 연산, 속성, 의미를 정의합니다. 문서의 모든 예시는 Llama-3.1 8B Decoder Layer 중간 규모 구성(dim 64, head 8개, KV head 2개)을 실제로 변환한 결과에서 가져왔습니다.

<br>

## 1. 개요

NPU 특화 IR은 표준 IR과 NPU 커널 사이에 두는 중간 표현입니다. 표준 IR의 연산 중 실제 계산을 하는 연산을 NPU가 처리하는 단위의 연산(`rngd.*`)으로 바꾸고, 그 밖의 연산(텐서 모양 변경, 상수, 모듈 구조)은 표준 IR 연산 그대로 둡니다. 따라서 NPU 특화 IR은 `rngd.*` 연산과 일부 표준 연산이 함께 있는 MLIR 모듈입니다(6절).

```
PyTorch 모델 ──torch-mlir──▶ 표준 IR (linalg, arith, math, tensor) ──NPU 특화 IR 변환──▶ NPU 특화 IR (rngd.* + 남은 표준 연산) ──▶ vISA 커널
```

**참조 해석기(v0.9.0).** `rngd_pipeline/rngd_interp.py`는 이 문서 4절의 정의대로 `rngd.*` 연산과 남은 표준 연산을 numpy(f64)로 실행합니다. 검증의 Level 2.5는 이 실행 결과를 표준 IR(linalg) 실행 결과와 비교해, 변환이 계산의 의미를 바꾸지 않았는지 숫자로 확인합니다. v0.9.2부터 예시 입력과 그 ×10, ×0.01, 절댓값의 4종 입력으로 비교합니다. 명세에 없는 연산·속성, shape이 맞지 않는 연산, 값이 채워지지 않은 텐서(`tensor.empty`)를 값으로 읽는 연산은 해석 오류(검증 실패)입니다. 이 문서와 해석기가 다르면 해석기를 문서에 맞춰 고칩니다.

명세를 공개하는 목적은 두 가지입니다. 파이프라인 사용자가 변환 결과를 정확히 해석할 수 있게 하고, 다른 NPU를 대상으로 같은 구조의 Dialect와 백엔드를 만들려는 개발자에게 참조가 되게 하는 것입니다(7절).

<br>

## 2. 표기 규칙

- `rngd.*` 연산은 MLIR generic 형식으로 표기합니다: `%결과 = "rngd.연산"(%피연산자, ...) {속성} : (입력 타입) -> 출력 타입`
- 모든 속성 값은 문자열입니다. 목록은 `"[0, 2, 1, 3]"`, 참·거짓은 `"true"`처럼 씁니다.
- 텐서 타입은 표준 IR의 타입을 그대로 유지합니다(예: `tensor<1x8x64xf32>`). 변환 단계에서는 모델의 데이터 타입(f32)을 유지하고, 커널 실행 단계의 데이터 타입은 변환 규칙 레지스트리가 연산 계열별로 정합니다(8절).
- shape은 앞 축부터 0번으로 셉니다.
- 4절의 예시는 연산 자체의 속성만 보이도록 최적화 마커(5절)를 생략했습니다.

<br>

## 3. 연산 요약

| 연산 | 의미 | 피연산자 | 속성 | 원본 표준 연산 |
|:--|:--|:--|:--|:--|
| `rngd.gemm` | 행렬 곱 | 2개 | `transpose_rhs` (선택) | `linalg.matmul` |
| `rngd.batch_gemm` | 배치 행렬 곱 | 2개 | `transpose_rhs` (선택) | `linalg.batch_matmul` |
| `rngd.gemv` | 행렬·벡터 곱 | 2개 | 없음 | `linalg.matvec` |
| `rngd.dot_product` | 벡터 내적 | 2개 | 없음 | `linalg.dot` |
| `rngd.elementwise` | 원소 단위 연산 | 1~2개 | `op` | 원소 단위 `linalg.generic` |
| `rngd.reduce` | 축 방향 축소 | 1개 | `op` | 축약 축이 있는 `linalg.generic` |
| `rngd.transpose` | 축 순서 변경 | 1개 | `in_shape`, `out_shape`, `perm` | 입력을 그대로 내보내는 `linalg.generic` (축 순서가 바뀐 indexing map) |
| `rngd.broadcast` | 크기 1인 축 늘리기 | 1개 | `in_shape`, `out_shape`, `broadcast_dims` | 입력을 그대로 내보내는 `linalg.generic` (상수 축이 있는 indexing map) |

설계 단계에서 함께 정의했지만 현재 변환 단계에서 만들지 않는 연산(`rngd.fill`, `rngd.conv2d`)은 4.9절에 적었습니다.

<br>

## 4. 연산별 정의

### 4.1 `rngd.gemm`

2차원 행렬 곱 `C[M,N] = A[M,K] × B[K,N]`입니다.

| 구분 | 내용 |
|:--|:--|
| 피연산자 | `A` (M×K), `B` (K×N, `transpose_rhs`가 있으면 N×K) |
| 결과 | `C` (M×N) |
| 속성 | `transpose_rhs = "true"`: 두 번째 피연산자를 전치한 뒤 곱합니다. 속성이 없으면 전치하지 않습니다. |
| 변환 조건 | `linalg.matmul`. 출력 초기화(`linalg.fill`)는 흡수되어 사라집니다. |
| 전치 결합 | 두 번째 피연산자가 **마지막 두 축만 바꾸는 전치**(`linalg.generic`)에서 오면, 그 전치를 흡수하고 원래 텐서를 피연산자로 쓰며 `transpose_rhs`를 붙입니다. 전치와 행렬 곱 사이에 단순 복사만 있으면 함께 흡수하고, 확장이나 다른 축의 전치가 끼어 있으면 결합하지 않습니다. |

```mlir
// nn.Linear(64, 64): 가중치 전치, 출력 초기화, 행렬 곱의 세 연산이 하나로 결합됨
%29 = "rngd.gemm"(%28, %8) {transpose_rhs = "true"} : (tensor<8x64xf32>, tensor<64x64xf32>) -> tensor<8x64xf32>
```

### 4.2 `rngd.batch_gemm`

배치 행렬 곱 `C[V,M,N] = A[V,M,K] × B[V,K,N]`입니다. 피연산자, 결과, `transpose_rhs`의 의미와 결합 조건은 `rngd.gemm`과 같고, 앞에 배치 축 V가 붙습니다.

```mlir
// Attention의 점수 계산 (Kᵀ는 앞의 rngd.transpose가 처리)
%69 = "rngd.batch_gemm"(%67, %68) : (tensor<8x8x8xf32>, tensor<8x8x8xf32>) -> tensor<8x8x8xf32>
```

### 4.3 `rngd.gemv`, 4.4 `rngd.dot_product`

각각 `linalg.matvec`(행렬·벡터 곱)과 `linalg.dot`(1차원 벡터 내적)에 대응합니다. 속성은 없습니다. Llama 계열 Decoder Layer에는 나타나지 않습니다. `rngd.gemv`는 사용자 모델에서 `torch.mv`를 쓰는 경우에 나타납니다. `rngd.dot_product`는 대응 규칙만 있고, 고정한 torch-mlir 버전에서는 1차원 `torch.matmul`과 `torch.dot`이 모두 `linalg.dot`이 아닌 곱셈+축소(`linalg.generic`)로 내려가므로 현재 변환 결과에는 나타나지 않습니다(곱셈과 축소 연산으로 올바르게 변환됨).

### 4.5 `rngd.elementwise`

원소마다 같은 계산을 하는 연산입니다. 어떤 계산인지는 `op` 속성으로 나타냅니다.

| `op` 값 | 계산 | 피연산자 | 원본 |
|:--|:--|:--|:--|
| `add`, `sub`, `mul`, `div` | 사칙 연산 | 2개 | `arith.addf`, `subf`, `mulf`, `divf` |
| `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sin`, `cos`, `erf` | 단항 수학 함수 | 1개 | `math.*` |
| `pow2` | 제곱 | 1개 | 지수가 2인 `math.powf` |
| `negf` | 부호 반전 | 1개 | `arith.negf` (RoPE의 rotate_half 등) |
| `sigmoid` | 1 / (1 + e⁻ˣ) | 1개 | `arith.negf`, `math.exp`, `arith.addf`, `arith.divf`로 이루어진 본문 |
| `relu` | max(x, 0) (`nn.ReLU`, `F.relu`, `torch.clamp(min=0)`) | 1개 | `arith.cmpf`(x와 0 비교), `arith.select`(x 또는 0)로 이루어진 본문 |
| `gelu` | x·0.5·(1 + erf(x/√2)) (PyTorch `nn.GELU()` 기본, erf 방식) | 1개 | `arith.divf`(√2), `math.erf`, `arith.addf`(1), `arith.mulf`(0.5), `arith.mulf`(x)로 이루어진 본문 |

- **본문 판별**: `linalg.generic`의 본문(body)에 위 계산 중 하나만 있으면 해당 `op`로 바꿉니다. 본문이 여러 계산으로 이루어진 경우는 `sigmoid`, `gelu`, `relu`만 인식하며, 그 밖의 조합은 변환하지 않고 미분류로 남깁니다. `gelu`는 연산 순서, 상수 값(√2, 1, 0.5), 데이터 흐름(같은 x를 나누고 다시 곱함)을 모두 확인해 비슷한 다른 식을 GELU로 판별하지 않습니다. tanh 근사 GELU(`approximate="tanh"`)는 고정한 torch-mlir 버전에서 `linalg`로 내려가지 않아 대상이 아닙니다. `relu`는 비교 상수가 0이고 고르는 값이 같은 x와 0일 때만 인식하며(`max(x, 1)`, Leaky ReLU 등은 제외), 비교 방향은 `arith.cmpf`의 `predicate` 속성으로 읽습니다.
- **크기가 다른 피연산자**: 두 피연산자의 shape이 다르면 크기 1인 축을 상대 쪽 크기로 늘려 계산합니다. 예를 들어 RMSNorm의 정규화는 `[1, 8, 64]`와 `[1, 8, 1]`을 곱합니다.
- **상수와의 연산**: torch-mlir는 스칼라 상수와의 연산(RMSNorm의 `/dim`, `+eps`, Attention의 `×scale` 등)을 "입력 하나 + 빈 출력 텐서" generic의 본문에서 상수를 직접 읽는 식(`divf %in, %cst`)으로 표현합니다. 변환은 본문 연산의 실제 피연산자를 확인해, 상수면 **그 값으로 채운 상수 텐서**(`arith.constant dense<값>`)를, 출력 누적값이면 출력 텐서를 피연산자로 씁니다. 피연산자 순서(예: `c / x`)도 본문 그대로 지킵니다. 어느 쪽도 아니거나 출력 텐서가 빈 텐서면 변환하지 않습니다. (v0.8.x까지는 빈 출력 텐서를 그대로 두 번째 피연산자로 써서 상수 값이 NPU 특화 IR에서 사라졌습니다. v0.9.0에서 고쳤습니다.)
- **방송 규칙 확인**: 입력의 indexing map이 위 규칙(뒤쪽 축 정렬, 크기 1 축 늘리기)과 다르면 변환하지 않습니다.

```mlir
%19 = "rngd.elementwise"(%arg0) {op = "pow2"} : (tensor<1x8x64xf32>) -> tensor<1x8x64xf32>
%26 = "rngd.elementwise"(%arg0, %25) {op = "mul"} : (tensor<1x8x64xf32>, tensor<1x8x1xf32>) -> tensor<1x8x64xf32>
%103 = "rngd.elementwise"(%101) {op = "sigmoid"} : (tensor<1x8x128xf32>) -> tensor<1x8x128xf32>
```

### 4.6 `rngd.reduce`

하나 이상의 축을 따라 값을 모으는 연산입니다.

| 구분 | 내용 |
|:--|:--|
| `op` | `sum` (본문이 `arith.addf`), `max` (본문이 `arith.maximumf` 또는 `arith.maxf`) |
| 결과 shape | 축소한 축의 크기가 1로 남습니다(축을 없애지 않음). |
| 축소 축 | 현재 속성으로 기록하지 않습니다. 입력과 출력 shape을 비교해 크기가 1로 줄어든 축으로 해석합니다(9절 한계 참고). |
| 실행 | NPU에서 실행합니다(행 단위 축소 커널, v0.10.0). v0.9.2까지는 CPU 대체로 표시했습니다(5절). |

```mlir
%22 = "rngd.reduce"(%19) {op = "sum"} : (tensor<1x8x64xf32>) -> tensor<1x8x1xf32>
%76 = "rngd.reduce"(%71) {op = "max"} : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x1xf32>
```

### 4.7 `rngd.transpose`

텐서의 축 순서를 바꿉니다. 값은 바꾸지 않습니다.

| 속성 | 의미 |
|:--|:--|
| `perm` | 출력의 j번째 축이 입력의 몇 번째 축인지 나타내는 목록. `perm = "[0, 2, 1, 3]"`이면 출력 축 순서는 입력의 (0, 2, 1, 3)번 축입니다. |
| `in_shape`, `out_shape` | 입력과 출력 shape. 확인용이며, 의미는 `perm`이 결정합니다. |

**판별 기준**: 입력을 그대로 내보내는 `linalg.generic`의 입력·출력 indexing map을 비교해, 모든 축이 일대일로 대응하면서 순서가 바뀌었으면 전치로 봅니다. shape만으로는 판별하지 않습니다. 축 크기가 같으면(예: `[1, 8, 8, 8]`) 전치와 다른 연산을 구분할 수 없기 때문입니다.

```mlir
// 어텐션 헤드 분할: [batch, seq, head, dim] → [batch, head, seq, dim]
%32 = "rngd.transpose"(%30) {in_shape = "[1, 8, 8, 8]", out_shape = "[1, 8, 8, 8]", perm = "[0, 2, 1, 3]"} : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
```

### 4.8 `rngd.broadcast`

크기가 1인 축을 늘려 같은 값을 반복합니다.

| 속성 | 의미 |
|:--|:--|
| `broadcast_dims` | 입력에서 크기 1이었다가 늘어나는 출력 축의 번호 목록 |
| `in_shape`, `out_shape` | 입력과 출력 shape |

**판별 기준**: 입력 indexing map에 상수(0) 축이 있거나 축이 모자라면 확장으로 봅니다. 입력과 출력의 indexing map이 같은 단순 복사도 `broadcast_dims = "[]"`인 `rngd.broadcast`로 표현합니다.

```mlir
// GQA: 키·값 헤드 2개를 질의 헤드 수에 맞춰 늘림
%60 = "rngd.broadcast"(%58) {broadcast_dims = "[2]", in_shape = "[1, 2, 1, 8, 8]", out_shape = "[1, 2, 4, 8, 8]"} : (tensor<1x2x1x8x8xf32>) -> tensor<1x2x4x8x8xf32>
// 크기 1인 배치 축 (실제 값은 바뀌지 않음)
%87 = "rngd.broadcast"(%86) {broadcast_dims = "[0]", in_shape = "[1, 8, 8, 8]", out_shape = "[1, 8, 8, 8]"} : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
```

### 4.9 설계에 정의되었으나 현재 만들지 않는 연산

| 연산 | 설계상 의미 | 현재 처리 |
|:--|:--|:--|
| `rngd.fill` | 상수 채우기·초기화 | 행렬 곱의 출력 초기화는 행렬 곱 연산에 흡수되고, 나머지 `linalg.fill`은 표준 연산으로 남습니다(6절). |
| `rngd.conv2d` | 2차원 합성곱 | 변환 규칙이 없습니다. 합성곱 계열 모델 지원 시 추가합니다. |

<br>

## 5. 최적화 마커

NPU 특화 IR 변환과 복합 패턴 식별이 끝난 뒤, 식별 결과와 실행 위치를 `rngd.*` 연산의 **보조 속성**으로 남깁니다. 이름이 `rngd.`으로 시작하는 속성은 연산의 의미에 영향을 주지 않으며, 지워도 계산 결과는 같습니다. 특화 커널로 바꿀 수 있는 범위와 NPU에서 직접 실행하지 않는 연산을 IR만 보고 알 수 있게 하는 것이 목적입니다.

| 속성 | 의미 | 값 |
|:--|:--|:--|
| `rngd.fusion` | 연산이 속한 복합 연산 패턴 그룹. 여러 그룹에 겹쳐 속하면 모두 적습니다. | `"[rmsnorm_0]"`, `"[softmax_0, attention_0]"` |
| `rngd.kernel_hint` | 그 그룹을 하나로 대체할 수 있는 특화 커널 후보. `rngd.fusion`과 같은 순서입니다. | `"[fused_rmsnorm]"` |
| `rngd.exec` | 실행 위치가 NPU가 아님(CPU 대체)을 표시합니다. 표시가 없으면 NPU입니다. | `"cpu_fallback"` |
| `rngd.exec_reason` | CPU 대체 사유 코드 (v0.10.0). `rngd.exec`와 함께만 붙습니다. | `"simulator-unsupported"` |

그룹 이름은 패턴 종류(소문자)와 같은 종류 안에서의 순번으로 만듭니다. 패턴 종류와 커널 후보의 대응은 다음과 같습니다.

| 패턴 | 커널 후보 | 범위 |
|:--|:--|:--|
| RMSNorm | `fused_rmsnorm` | 제곱, 평균, 역제곱근, 정규화, 가중치 곱 |
| Softmax | `fused_softmax` | 최댓값, 빼기, 지수, 합, 나누기 |
| SiLU | `fused_silu` | sigmoid와 곱 |
| GELU | `fused_gelu` | `gelu` 연산 |
| ReLU | `fused_relu` | `relu` 연산 |
| Residual | `fused_residual_add` | 잔차 더하기 |
| Attention | `fused_attention` | Q·K·V 프로젝션, RoPE, 점수 계산, Softmax, 가중합, 출력 프로젝션까지 포함한 블록 |
| FFN (SwiGLU) | `fused_swiglu_ffn` | gate·up 프로젝션, SiLU, 곱, down 프로젝션 (Llama 등) |
| FFN (GeGLU) | `fused_geglu_ffn` | gate·up 프로젝션, GELU, 곱, down 프로젝션 (Gemma 등) |
| FFN (GELU) | `fused_gelu_ffn` | up 프로젝션, GELU, down 프로젝션 (GPT-2, BERT 등) |
| FFN (ReGLU) | `fused_reglu_ffn` | gate·up 프로젝션, ReLU, 곱, down 프로젝션 (PaLM 등) |
| FFN (ReLU) | `fused_relu_ffn` | up 프로젝션, ReLU, down 프로젝션 |

`rngd.exec = "cpu_fallback"`은 시뮬레이터나 vISA가 실행할 수 없는 연산에만 붙이며, 사유 코드(`rngd.exec_reason`)를 함께 붙입니다. 사유 코드와 설명은 `rngd_pipeline/exec_trace.py`의 `FALLBACK_REASONS`에, 사유를 확인하는 시험은 `kernels/src/probe_sim.rs`에 있습니다. v0.10.0 기준으로 CPU 대체로 표시하는 연산은 없습니다. v0.9.2까지는 `rngd.reduce`를 「시뮬레이터가 독립 Reduce를 처리하지 않음」으로 표시했으나, furiosa-opt 0.10 기능 시뮬레이터에서 행 단위 합·최댓값이 실행됨을 확인해(2026. 12. 10.) NPU 실행으로 바꿨습니다.

```mlir
// 표시 형식 (CPU 대체로 표시할 경우)
%22 = "rngd.reduce"(%19) {op = "sum", rngd.exec = "cpu_fallback", rngd.exec_reason = "simulator-unsupported", rngd.fusion = "[rmsnorm_0]", rngd.kernel_hint = "[fused_rmsnorm]"} : (tensor<1x8x64xf32>) -> tensor<1x8x1xf32>
// Softmax와 Attention 두 패턴에 겹쳐 속한 연산 (NPU 실행, 표시 없음)
%76 = "rngd.reduce"(%71) {op = "max", rngd.fusion = "[softmax_0, attention_0]", rngd.kernel_hint = "[fused_softmax, fused_attention]"} : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x1xf32>
```

**실행 위치 대조 (v0.10.0).** 표시만으로는 검증 커널이 그 연산을 실제로 어디서 실행했는지 알 수 없습니다. 그래서 검증 커널은 연산마다 실행 위치를 한 줄씩 기록하고(`RNGD_EXEC {"ops":[번호], "expect":"elementwise.pow2", "place":"npu", ...}`), 파이프라인이 이 기록을 IR 표시와 대조합니다. 연산 번호는 `rngd.*` 연산이 나타나는 순서이며, 기록의 `expect`(연산 종류와 `op`)가 IR과 달라도 실패합니다. 실행 위치는 `npu`(vISA 커널로 실행), `layout`(값을 바꾸지 않는 transpose·broadcast를 다음 커널에 적재할 때 처리), `cpu_fallback`(CPU 대체 표시 연산), `cpu`(표시 없이 CPU 실행, 항상 위반) 중 하나입니다. 실행 기록이 필수인 커널(세 규모의 Decoder Layer와 Attention 패턴, 기본·중간 규모는 v0.11.0부터)은 기록이 빠지거나 표시와 다르면 Level 3가 실패합니다.

마커는 현재 식별 결과를 표시만 하며, 실제로 특화 커널로 바꾸는 패스는 이후 단계에서 이 속성을 읽어 동작하게 합니다.

<br>

## 6. NPU 특화 IR에 남는 표준 연산

변환 후에도 다음 표준 연산은 그대로 남습니다. Llama-3.1 8B Decoder Layer 중간 규모 구성의 개수를 함께 적었습니다.

| 구분 | 연산 | 개수 | 의미 |
|:--|:--|:--:|:--|
| 데이터 배치 | `tensor.expand_shape`, `tensor.collapse_shape`, `tensor.extract_slice`, `tensor.concat`, `tensor.empty` | 38 | 텐서 모양만 바꾸거나 메모리를 준비하며, 계산은 없음 |
| 흡수 대상 | `arith.constant`, `linalg.fill` | 27 | 상수와 초기화. 인접 NPU 연산에 통합될 수 있음. 스칼라 상수와의 원소 연산이 쓰는 상수 텐서 5개 포함(4.5절, v0.9.0) |
| IR 구조 | `builtin.module`, `func.func`, `func.return`, `ml_program.global` | 4 | 모듈·함수 정의 |

<br>

## 7. 백엔드 인터페이스

변환 단계는 NPU 특화 IR과 함께, 바꾼 연산마다 커널 구성에 필요한 정보를 **커널 명세**(`RngdSpec`)로 남깁니다. NPU 백엔드는 IR을 다시 해석하지 않고 이 명세로 커널을 고르거나 만들 수 있습니다.

| 필드 | 의미 | 사용하는 연산 계열 |
|:--|:--|:--|
| `family` | 연산 계열: `elementwise`, `contraction`, `reduce`, `layout` | 전체 |
| `rngd_op` | 연산 이름 (예: `add`, `gemm`, `reduce_sum`, `transpose`) | 전체 |
| `shape` | 출력 shape | elementwise, reduce, layout |
| `batch`, `m`, `k`, `n` | 행렬 곱의 배치와 각 축 크기 | contraction |
| `reduce_axes` | 축소한 축 번호 | reduce |

**다른 NPU로 확장할 때**에는 표준 IR 변환, 연산 분류, 복합 패턴 식별, 검증 체계는 그대로 두고 다음 세 가지만 바꾸면 됩니다.

1. 대상 Dialect의 연산과 변환 규칙 (`rewrite_to_rngd`에 해당하는 부분)
2. 변환 규칙 레지스트리의 대응 연산, 데이터 타입, 허용 오차
3. 커널 백엔드 (`rngd_pipeline/kernel_backend.py`): 커널 명세를 받아 해당 NPU의 커널을 실행하는 부분

<br>

## 8. 변환 규칙 레지스트리와 판정 기준

변환 규칙 레지스트리(`registry/rngd_registry.sql`)는 26개 항목으로, 각 항목에 원본 연산, 대응 NPU 특화 IR 연산, 실행 데이터 타입, 허용 오차와 그 근거를 담습니다. 연산 계열별 판정 기준은 다음과 같습니다.

| 연산 계열 | 항목 | 실행 데이터 타입 | 허용 오차 |
|:--|:--|:--|:--|
| contraction | gemm, batch_gemm, gemv, dot_product | bf16 | 상대 오차 5% 이하 (분모 하한 0.01) |
| elementwise | add, sub, mul, div, exp, log, sqrt, rsqrt, tanh, sin, cos, erf, pow2, sigmoid, silu, negf, gelu, relu | f32 | 상대 오차 0.1% 이하 (분모 하한 0.001) |
| reduce | reduce_sum, reduce_max | f32 | 상대 오차 1% 이하 (분모 하한 0.001) |
| layout | transpose, broadcast | f32 | 값이 정확히 같아야 함 |

상대 오차는 `max_diff / max(ref_max, 분모 하한)`입니다(`max_diff`: 기대값과 실제값의 모든 원소 중 최대 오차, `ref_max`: 기대값의 최대 절댓값). v0.8.0부터 Level 3 판정은 레지스트리의 `tolerance_families` 표 하나만 기준으로 하며, 각 규칙의 `tolerance` 열은 이 표를 사람이 읽는 형태로 적은 것입니다(CI가 둘이 같은지 확인). 판정 절차는 [체험 가이드](GUIDE.md)의 「Level 3 판정 기준」을 참고하세요.

레지스트리의 `status`는 커널 쪽 지원 상태입니다. 현재 26개 항목 모두 `done`(검증 완료)이며, `silu`는 아래 9절처럼 변환 단계에서 하나의 연산으로 합치지 않습니다.

<br>

## 9. 현재 한계

| 항목 | 내용 | 대응 계획 |
|:--|:--|:--|
| 축소 축 미기록 | `rngd.reduce`는 축소 축을 속성으로 남기지 않습니다. 입력 축의 크기가 원래 1이면 IR만으로는 축소 축을 알 수 없습니다(커널 명세의 `reduce_axes`에는 남음). | `axes` 속성 추가 |
| 복합 본문 | 원소 단위 본문 중 `sigmoid`, `gelu`, `relu` 외의 복합 계산은 변환하지 않습니다. tanh 근사 GELU는 torch-mlir 고정 버전의 한계로 대상이 아닙니다. | 사용 빈도가 높은 조합부터 규칙 추가 |
| SiLU | SiLU는 `sigmoid`와 `mul` 두 연산으로 표현되며, 하나의 `op = "silu"` 연산으로 합치지는 않습니다. | 복합 패턴 식별 결과를 IR 표시로 연결할 때 함께 검토 |
| 미생성 연산 | `rngd.fill`, `rngd.conv2d`는 정의만 있고 만들지 않습니다(4.9절). | 대상 모델 확대 시 추가 |

<br>

## 10. 명세 버전 이력

| 명세 버전 | 파이프라인 | 변경 |
|:--|:--|:--|
| 0.1 | v0.1.2 | 첫 공개. `rngd.transpose`의 `perm`, `rngd.broadcast`의 `broadcast_dims` 포함 (v0.1.1까지는 두 속성이 없었고, 전치·확장을 shape으로 판별) |
| 0.2 | v0.2.0 | 최적화 마커 추가 (`rngd.fusion`, `rngd.kernel_hint`, `rngd.exec`), `rngd.elementwise`에 `negf`(부호 반전) 추가 |
| 0.3 | v0.5.0 | `rngd.elementwise`에 `gelu`(erf 방식) 추가, 복합 패턴에 GELU와 GELU 계열 FFN(GELU, GeGLU) 및 커널 후보(`fused_gelu`, `fused_gelu_ffn`, `fused_geglu_ffn`) 추가 |
| 0.4 | v0.6.0 | 문서의 「재작성」을 「변환」으로 표현 정리, `rngd.elementwise`에 `relu` 추가, 복합 패턴에 ReLU와 FFN(ReGLU, ReLU) 및 커널 후보(`fused_relu`, `fused_reglu_ffn`, `fused_relu_ffn`) 추가 |
| 0.5 | v0.9.0 | **스칼라 상수와의 원소 연산이 상수 값을 잃던 오류 수정**: 상수를 같은 값으로 채운 상수 텐서로 전달(4.5절). 이항 원소 연산의 피연산자 순서·방송 규칙 확인 추가. 참조 해석기(`rngd_interp.py`)와 Level 2.5 검증 추가. elementwise 허용 오차 1% → 0.1%(8절) |
