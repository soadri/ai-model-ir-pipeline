# 체험 가이드

AI 모델 변환(표준 IR) 파이프라인을 내 PC에서 직접 실행해보는 방법입니다. Docker만 있으면 되고, 처음 실행까지 10분 정도 걸립니다.

<br>

## 1. 준비

**Docker**가 필요합니다.

| 운영체제 | 설치할 것 |
|:--|:--|
| Windows 10/11 | [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) (WSL 2 기반으로 설치) |
| macOS | [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/) |
| Linux | [Docker Engine](https://docs.docker.com/engine/install/) |

설치 후 터미널(Windows는 PowerShell)에서 아래 명령이 버전을 출력하면 준비가 끝난 것입니다.

```bash
docker --version
```

> [!NOTE]
> - 메모리 8GB 이상, 디스크 여유 공간 3GB 이상을 권장합니다.
> - 이미지는 `linux/amd64`용입니다. Apple Silicon Mac이나 ARM 기반 Windows 노트북에서는 에뮬레이션으로 실행되어 검증 시간이 몇 배 길어질 수 있습니다.
> - Docker Desktop은 일정 규모 이상의 기관에서 업무로 쓸 때 유료 구독이 필요할 수 있습니다. 소속 기관의 라이선스 정책을 확인하시고, 필요하면 무료 대안인 [Rancher Desktop](https://rancherdesktop.io/)이나 [Podman Desktop](https://podman-desktop.io/)을 사용하셔도 됩니다.

<br>

## 2. 실행

아래 한 줄로 이미지를 받고 체험 서버를 실행합니다. 처음에는 이미지(약 380MB)를 내려받느라 1~3분 정도 걸립니다.

```bash
docker run --rm -p 127.0.0.1:8100:8100 ghcr.io/soadri/ai-model-ir-pipeline:0.11
```

전에 같은 태그의 이미지를 받은 적이 있으면, 먼저 `docker pull ghcr.io/soadri/ai-model-ir-pipeline:0.11`로 새로 받으세요.

> MINOR까지 적은 태그(예: `0.9`)는 같은 계열의 **최신 오류 수정 버전**을 가리킵니다. 지금 어떤 버전인지는 [소개 페이지](https://soadri.github.io/ai-model-ir-pipeline/)나 [Release](https://github.com/soadri/ai-model-ir-pipeline/releases)에서, 실행 중인 버전은 대시보드 오른쪽 위에서 확인할 수 있습니다.

`Uvicorn running on http://0.0.0.0:8100` 메시지가 나오면 브라우저에서 **http://localhost:8100** 에 접속합니다. 종료하려면 터미널에서 `Ctrl+C`를 누르세요.

> [!WARNING]
> 사용자 모델 분석은 입력한 PyTorch 코드를 체험 서버 안에서 그대로 실행합니다. 위 명령처럼 `127.0.0.1`로만 열어서 본인 PC에서만 접속하세요.

<br>

## 3. 해볼 것

### ① 기본 모델 검증

왼쪽 **기본 모델** 탭에서 검증 규모를 고르고 **변환과 검증 실행**을 누릅니다.

| 검증 규모 | 정상 결과 | 소요 시간 |
|:--|:--|:--|
| 기본 규모 (dim 16) | 커버리지 100%, NPU dialect 연산 49개, Level 1-2 13/13, Level 3 2/2 (Decoder Layer, Attention 패턴), 패턴 단위 NPU 검증 6/6 | 약 15초 |
| 중간 규모 GQA (dim 64) | 커버리지 100%, NPU dialect 연산 52개, Level 1-2 13/13, Level 3 2/2 (Decoder Layer, Attention 패턴), 패턴 단위 NPU 검증 6/6 | 약 30초 |

결과 화면의 **변환 단계**에서 PyTorch 모델이 표준 MLIR(linalg)을 거쳐 NPU 특화 IR로 낮아지는 과정을, **IR 보기**에서 변환된 연산 목록과 IR 전체를 확인할 수 있습니다.

### ② 사용자 모델 분석

왼쪽 **사용자 모델** 탭에서 예시를 불러와 실행해봅니다. 변환이 모두 되는 모델과 일부만 되는 모델을 하나씩 해보면 차이를 볼 수 있습니다.

| 예시 | 예상 커버리지 | 볼 것 |
|:--|:--|:--|
| SwiGLU FFN · Llama | 100% | 모든 연산이 NPU dialect 연산으로 변환. `nn.Linear`의 가중치 transpose와 행렬 곱이 `transpose_rhs` 속성을 가진 하나의 `gemm`으로 결합 |
| GELU FFN · GPT-2 | 100% | GELU가 표준 IR에서 기본 연산 5개로 풀렸다가 `gelu` 연산 하나로 합쳐지고, GELU·FFN 패턴으로 식별 |
| MoE+SwiGLU · Mixtral | 92% | **아직 변환하지 못한 연산**에 반복문 인덱스 계산(정수→실수 변환)이 표시되고, 구성 연산과 이유가 함께 나옴 |
| GQA Attention · Llama | 100% | Q·K·V 투영은 `gemm`, 점수 계산과 가중합은 `batch_gemm`으로 변환되고 Softmax가 복합 패턴으로 식별 |

예시 코드를 고치거나 직접 작성한 모델을 넣어봐도 됩니다. `nn.Module`을 상속한 클래스를 정의하고 마지막에 `model`과 `x` 변수를 선언하면 됩니다.

### ③ 변환 규칙 보기

상단 **변환 규칙**에서 표준 IR 연산이 어떤 NPU 특화 IR 연산으로 바뀌는지 26개 규칙을 볼 수 있습니다. 연산 이름이나 커널 체인으로 검색하고(예: `relu`, `Erf`), 행을 누르면 무엇과 비교해 검증하는지와 통과·실패의 의미가 펼쳐집니다.

<br>

## 4. 결과 읽는 법

| 항목 | 의미 |
|:--|:--|
| 변환 커버리지 | 계산 연산 중 NPU 특화 IR로 변환된 비율. 분모는 「변환된 연산 + CPU 대체 연산 + 미분류 연산 중 계산 본문이 있는 연산」이며, 데이터 형태 변환·인접 연산에 흡수된 연산·모듈 구조 요소는 계산 연산이 아니므로 뺍니다. 100% 미만이면 변환 규칙이 없어 CPU에서 처리되는 연산이 있다는 뜻입니다. |
| 복합 패턴 | 여러 기본 연산으로 풀린 RMSNorm, Softmax, SiLU, FFN 같은 덩어리를 식별한 결과입니다(규칙 기반). 판별 가정은 아래 「복합 패턴 판별 가정」에 있습니다. |
| 예시 기반 식별 | 예시로 만든 패턴 템플릿으로 같은 덩어리를 따로 찾아, 규칙 기반 결과와 몇 개가 일치하는지 보여 줍니다. 템플릿이 없는 패턴(Attention)은 「템플릿 없음」으로 표시됩니다. |
| Level 1-2 | 변환된 IR의 구조(shape, dtype, 연결 관계 등)와 표준 IR 실행 결과가 PyTorch와 일치하는지 확인합니다. 마지막 항목 **NPU 특화 IR 수치 의미(Level 2.5)**는 변환된 NPU 특화 IR을 명세(IR_SPEC.md)대로 numpy로 실행해 표준 IR 실행 결과와 비교합니다(상대 오차 0.01% 이하). 입력은 예시 입력, 그 10배, 0.01배, 절댓값의 4종이며 모두 통과해야 합니다. 크기가 다른 입력을 쓰면 RMSNorm의 eps처럼 예시 입력 하나에서는 결과에 거의 드러나지 않는 상수의 오류도 찾을 수 있습니다. 변환 규칙이 연산을 잘못 대응시키거나 속성·상수를 빠뜨리면 이 항목이 실패합니다. 해석할 수 없는 연산이 있어도 실패입니다. |
| Level 3 | NPU 시뮬레이터(Functional)에서 실행한 결과를 PyTorch 기준값과 비교합니다. 기본 모델은 Decoder Layer 전체와 Attention 패턴을 NPU 특화 IR 표시대로 실행해 최종 출력과 층 안의 중간 출력 13곳을 비교하고(v0.11.0), 아래 **패턴 단위 NPU 검증**에 패턴 6종의 결과를 표시합니다. 판정 기준은 아래 표와 같습니다. |

Level 3는 연산 결과의 정합성을 확인하는 단계이며, 실제 NPU에서의 실행 성능을 나타내지 않습니다.

### 복합 패턴 판별 가정

규칙 기반 식별은 데이터 흐름 간선(형태 변환·슬라이스·이어 붙이기를 지나는 간선 포함)을 따라 다음 가정으로 판별합니다. 가정에 맞지 않는 구조는 식별되지 않거나 다르게 식별될 수 있습니다.

| 패턴 | 판별 기준과 가정 |
|:--|:--|
| Attention | Softmax의 입력을 거슬러 가장 가까운 행렬 곱(점수)의 두 입력이 각각 행렬 곱(Q·K 프로젝션)에서 오고, Softmax 출력이 다음 행렬 곱(가중합)에 들어가며 그 다른 입력이 행렬 곱(V 프로젝션)에서 와야 합니다. 범위는 가장 앞의 프로젝션부터 가중합 뒤의 출력 프로젝션까지입니다. 프로젝션이 없는 구조(MoE 라우터의 Softmax 등)는 Attention이 아닙니다. |
| Residual | 한쪽 입력이 모델 입력(함수 인자)인 덧셈, 또는 두 입력의 연산 순번 차이가 5 이상인 덧셈을 잔차 연결로 봅니다. 순번 차이가 작은 잔차 연결이나, 순번 차이가 큰 일반 덧셈은 잘못 판별될 수 있습니다. |
| FFN (단순형) | 행렬 곱 → 활성화 → 행렬 곱 사이에 다른 계산이 없어야 합니다. 예외로 **bias가 있는 Linear**의 bias 덧셈(행렬 곱 결과에 상수를 더하는 연산)은 FFN에 포함합니다(v0.9.2, GPT-2·BERT 식: 행렬 곱 → bias → 활성화 → 행렬 곱 → bias). 상수가 아닌 값을 더하는 덧셈이 끼면 FFN으로 보지 않습니다. |
| RMSNorm, Softmax | 구성 연산이 정해진 순서로 이어져야 합니다(RMSNorm: 제곱 → 합 → 나누기 → 더하기 → 역제곱근 → 곱 → 곱). |

### 지원 범위의 한계

- **동적 shape는 지원하지 않습니다.** 변환은 예시 입력(`x`)의 shape로 고정되며, 길이가 다른 입력에는 다시 변환해야 합니다.
- PyTorch·torch-mlir는 2024. 1. 개발판에 고정되어 있습니다(최신 torch-mlir의 FX importer 경로는 아직 쓰지 않음).

### Level 3 판정 기준

커널은 기대값과 실제값의 **모든 원소**를 비교해 최대 오차(`max_diff`)와 기대값의 최대 절댓값(`ref_max`)만 출력하고, 판정은 파이프라인이 변환 규칙 레지스트리의 기준으로 한 곳에서 합니다.

- 통과 조건: `max_diff / max(ref_max, 분모 하한) ≤ 상대 허용 오차`. 분모 하한은 기대값이 0에 가까울 때만 작용합니다. 절대 오차와 상대 오차 중 하나만 만족하면 통과하는 방식은 쓰지 않습니다.
- 커널을 실행하기 전에 기준 데이터(입력, 가중치, 기대값)를 체크섬 목록(`kernels/data/SHA256SUMS`)과 대조하며, 하나라도 다르면 실패입니다.
- 측정값을 읽지 못하거나, 비교한 원소 수가 맞지 않거나, NaN·Inf가 있으면 실패입니다.
- 실행 위치 대조(v0.10.0): 커널은 NPU 특화 IR 연산마다 실행 위치(NPU, 적재 시 배치, CPU 대체)를 기록하고, 파이프라인이 IR 표시와 대조합니다. 실행 기록이 필수인 커널(세 규모의 Decoder Layer·Attention 패턴, 기본·중간 규모는 v0.11.0부터)은 기록이 빠지거나 IR이 NPU로 표시한 연산을 CPU에서 계산하면 실패입니다. 결과 화면의 모듈마다 「실행 위치」가 표시됩니다.
- 커널이 없어 시험하지 못한 모듈·레이어는 통과로 세지 않습니다. 사용자 모델은 모든 레이어를 시험해 통과하면 「전체 통과」, 시험하지 못한 레이어가 있으면 「부분 검증」으로 표시합니다.

<!-- tolerance-table: tests/invariants.py가 레지스트리 값과 대조합니다 -->
| 연산 계열 | 상대 허용 오차 | 분모 하한 | 해당 검증 |
|:--|--:|--:|:--|
| elementwise | 0.1% | 0.001 | RMSNorm, 활성화 함수(GELU, ReLU, SiLU), 원소 단위 연산 (f32 실행, 실측 오차 상대 1e-7 수준) |
| reduce | 1% | 0.001 | 축소 연산 |
| contraction | 5% | 0.01 | 행렬 곱(Linear), FFN, Attention, Decoder Layer |
| layout | 0% | 0 | 전치, 확장 (오차 0) |
<!-- /tolerance-table -->

<br>

## 5. 명령줄로 실행 (선택)

웹 화면 없이 바로 결과만 볼 수도 있습니다.

```bash
docker run --rm ghcr.io/soadri/ai-model-ir-pipeline:0.11 python -m server.cli verify --scale sim_mid
```

직접 작성한 모델 파일을 분석하려면 파일을 컨테이너에 연결합니다.

```bash
# macOS, Linux
docker run --rm -v "$PWD/my_model.py:/tmp/model.py:ro" \
  ghcr.io/soadri/ai-model-ir-pipeline:0.11 python -m server.cli convert /tmp/model.py
```

```powershell
# Windows PowerShell (줄바꿈 기호가 백틱 `)
docker run --rm -v "${PWD}\my_model.py:/tmp/model.py:ro" `
  ghcr.io/soadri/ai-model-ir-pipeline:0.11 python -m server.cli convert /tmp/model.py
```

<br>

## 6. 문제 해결

| 증상 | 해결 |
|:--|:--|
| `port is already allocated` | 8100번 포트를 다른 프로그램이 쓰고 있습니다. `-p 127.0.0.1:8200:8100`으로 바꾸고 http://localhost:8200 에 접속하세요. |
| 이미지를 받을 때 `denied`, 시간 초과 | 사내망에서 `ghcr.io` 접속이 막혀 있을 수 있습니다. 네트워크 담당자에게 허용을 요청하세요. |
| Windows에서 Docker가 시작되지 않음 | Docker Desktop 설정에서 **Use the WSL 2 based engine**이 켜져 있는지, Windows 기능에서 WSL이 설치되어 있는지 확인하세요. |
| 검증이 매우 느림 | ARM 기반 PC(Apple Silicon, Snapdragon)에서는 에뮬레이션으로 실행되어 느릴 수 있습니다. |
| "다른 작업이 실행 중" 안내 | 검증은 한 번에 하나씩 실행됩니다. 앞의 실행이 끝난 뒤 다시 시도하세요. |

### 서버로 운영할 때: 사용자 코드 격리

사용자 모델 분석은 입력한 코드를 그대로 실행합니다. 여러 사람이 쓰는 서버에서는 환경 변수 `RNGD_CUSTOM_SANDBOX=docker`로 사용자 코드를 컨테이너에 격리하세요. 요청마다 체험 이미지(`ghcr.io/soadri/ai-model-ir-pipeline:<MINOR>`, `RNGD_CUSTOM_SANDBOX_IMAGE`로 바꿀 수 있음)의 새 컨테이너를 네트워크·호스트 폴더 연결 없이, 권한을 모두 뺀 상태로 띄워 분석하고 끝나면 지웁니다. 컨테이너를 시작할 수 없으면 코드를 실행하지 않고 오류를 돌려줍니다. 기본값(`process`)은 별도 프로세스에서 시간 제한만 두고 실행하므로 서버 파일 읽기를 막지 못합니다. 외부에 공개하는 서버는 접근 토큰도 함께 설정하세요.

<br>

## 7. 의견 남기기

체험해보신 결과나 개선 의견은 [체험 의견 남기기](https://github.com/soadri/ai-model-ir-pipeline/issues/new?template=feedback.yml)로 알려주세요. 변환되지 않는 연산이나 오류를 발견하셨다면 [문제 신고](https://github.com/soadri/ai-model-ir-pipeline/issues/new?template=bug.yml)에 사용한 모델 코드와 함께 남겨주시면 큰 도움이 됩니다.
