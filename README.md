# TriCast

> **모델의 층별 비트폭을 자동 배분하고, 선택 축으로 칩 산술을 비트 단위로 에뮬레이트하며, 저비트 가중치 파일로 추론 프레임워크에 배포하는 양자화 프레임워크**

<p align="center"><img src="assets/readme/tune-demo.gif" alt="TriCast Auto-tune 6단계 실제 화면 데모" width="100%"></p>
<p align="center"><sub>실제 <code>tune.html</code> 6단계 리허설 화면 — 브라우저 최적 배분 계산 · 서버 설정 파일 생성 및 지문(SHA-256) 대조는 실시간 실행, 품질 수치(PPL)는 A100 측정 기록.</sub></p>

---

## 소프트웨어 구조와 동작 원리

<p align="center"><img src="assets/readme/architecture.png" alt="TriCast 소프트웨어 구조: 중요도 지표 측정 → 휴리스틱 배분 · 분석 JSON 기반 AI 튜닝 → 레시피 · 칩 산술 검증 → 가중치 압축 형식(GGUF · Safetensors · ONNX) 및 추론 프레임워크(vLLM · llama.cpp · ONNX Runtime · OpenVINO · TensorRT · PyTorch) 실행" width="100%"></p>

### 알고리즘 시각화 및 동작 원리

<p align="center"><img src="assets/readme/algorithm.png" alt="TriCast 알고리즘 단계별 시각화: 층별 중요도 표 측정 → 동적 계획법 196층 배분 지도 → 분석 JSON 기반 AI 4라운드 튜닝 및 코드 검증 게이트 → 단계별 PPL 개선 실측" width="100%"></p>

1. **중요도 지표 측정 (`app/autotune.py`, `app/packed_targets.py` → `table.json`)**
   - 층 내부의 단순 오차만 보면 실제 모델 품질 순위를 맞추지 못합니다. 그래서 **모델 탐색**에서는 Qwen3-0.6B의 196개 층 중 **딱 한 층만** 후보 16종(양자화 15종 + BF16 유지)으로 바꿨을 때 **모델 전체의 다음 토큰 예측 확률 분포가 원본에서 얼마나 달라지는지**(패치 바닥 오차를 뺀 `max(0, 변화량 − 바닥)`)를 중요도 지표로 잽니다.
   - **타깃 GGUF 배포(현재 Qwen3 지원)**에서는 이미 양자화된 실물 파일(`Q4_K_M`, `Q8_0` 등)과 원본 가중치 사이의 **층별 상대 제곱 오차(가중치 없음)**와 **실제 점유 바이트**를 잽니다(이 지표와 전체 모델 품질의 상관은 미검증이며, 계획은 `runtime_verified=false`로 기록).
2. **휴리스틱: 가산 근사 아래 동적 계획법 배분 (`app/autotune.py` → `grid.json` · `solution.json`)**
   - 층별 오차가 서로 더해진다는 **가산 근사(proxy)** 아래, **"디코더 Linear 가중치 평균 비트 ≤ 목표 용량"** 조건에서 **모든 층의 오차 합이 최소**가 되는 조합을 **동적 계획법으로 1초 내 정확히 계산**합니다(브라우저와 Python 결과 동일).
   - 그 결과 출력 변화가 큰 민감한 층에는 더 높은 비트가, 영향이 적은 층에는 더 낮은 비트가 자동 배정됩니다. (단, 가산 근사 자체의 한계 때문에 실제 전체 모델 품질은 별도로 검증합니다.)
3. **분석 JSON → AI 에이전트 분석 · 코드 검증 (`app/tune_loop.py` → `proposal.json`)**
   - `analyze()` 함수가 매 라운드 **현재 최선 배정**(`best`), 이전 측정 이력(`history`), 직전 거부 사유(`refused_last_round`), 손실 상위 12개 층과 대안(`loss_concentration`, `tabled_moves`), 예측 대 실측(`predicted_vs_measured`), 조정 가능한 옵션 범위(`option_space`), 방법 설명(`catalog`), 측정 원장에서 검색한 상위 6개 손실 층의 문서(`retrieved`, 수치마다 원장 ID 포함)를 **하나의 분석 JSON**으로 묶어 격리된 AI 에이전트에 전달합니다.
   - 에이전트는 이 JSON을 분석해 **실제 원장 ID를 인용**하며 세부 옵션(가중치 중요도 정렬, 보정 감쇠 값 등)이나 층 변경 수정안을 구조화 JSON으로 제안합니다.
   - 제안은 GPU 실행 전 **코드 검증 게이트**를 거쳐 예산 초과 · 존재하지 않는 ID 인용 · 소수 수치 불일치가 있으면 거부되고, **통과한 제안만** 라운드 단위로 묶어 검증 데이터(WikiText-2 validation)에서 실측합니다(2라운드 연속 무개선 또는 `stop` 시 종료).
4. **레시피 고정 · 칩 산술 에뮬레이션(선택 축) · 추론 프레임워크 배포 (`src/tricast/`, `scripts/quantizer/`)**
   - 채택된 배정은 코드 수정 없이 바이트 동일한 설정 파일(`recipe.yaml`, SHA-256 지문)로 고정됩니다. 칩별 반올림·덧셈 누산 규칙(NADPE)을 비트 단위로 재현하는 Triton 에뮬레이션 커널(독립 기준 1,716건 일치)은 별도 선택 축이며, 일반 튜닝 평가(fake-quant)와 배포 모델 패키지에는 칩 누산 산술이 들어가지 않습니다.
   - **배포 경로 구분**:
     - **GGUF 혼합 (`gguf_apply_plan.py`)**: `solution.json` 계획에 따라 같은 원본에서 사전 양자화된 후보 텐서들을 재양자화 없이 무손실 조립해 **vLLM(GGML) · llama.cpp**에서 실행합니다.
     - **표준 4비트 서빙 (`hf_packed_export.py`)**: 원본 HF 체크포인트에서 균일 W4A16으로 새로 양자화해 **vLLM(Machete · Marlin)**에서 실행합니다(`solution.json` 미사용).
     - **원본 혼합 패키지 · ONNX (`tricast.pack`, `tricast export-onnx`, `yolo_tune.py`)**: 레시피 기반 패키지(`Safetensors`)를 PyTorch 행 타일 복원(`--mode tiled`) 또는 **ONNX Runtime · OpenVINO · TensorRT**로 내보냅니다.

### 알고리즘 의사 코드

```text
입력: 원본 모델 M (디코더 Linear 층 집합 L), 목표 평균 비트 B, 후보 방법 목록 C

1. [중요도 측정] 각 층 i ∈ L, 각 후보 m ∈ C 에 대해:
     오차[i][m] = max(0, 단층_출력분포변화[i][m] - 패치_바닥오차[i])   # BF16 유지 = 0
                  # 타깃 GGUF 배포 시: 실물 압축 가중치와 원본의 상대 제곱 오차 (가중치 없음)
     비용[i][m] = 층 i 를 방법 m 으로 저장할 때의 비트 수 (디코더 Linear 가중치 기준)

2. [휴리스틱 최적 배분] 가산 근사(Σ 오차[i][m_i]) 아래 동적 계획법으로 정확 해 계산 (1초 이내):
     현재_최선 = argmin Σ_i 오차[i][m_i]   단, (Σ_i 비용[i][m_i]) / 디코더_Linear_파라미터수 ≤ B
     → grid.json (또는 타깃 배포용 solution.json, runtime_verified=false)

3. [분석 JSON + 검색 증강 AI 튜닝] (최대 R 라운드, 2라운드 연속 무개선 또는 stop 시 중단):
     상위_손실층 = 현재_최선에서 오차 기여가 큰 상위 12층 (원장 검색은 상위 6층)
     근거_문서   = 원장_검색(질의 = 상위_손실층)            # 숫자마다 원장 ID 포함 (catalogs=[])
     방법_카드   = 카탈로그_검색(현재 사용 중인 방법별 1건)   # 별도 경로 (ledgers=[])
     분석_JSON   = {best, history, refused_last_round, loss_concentration, tabled_moves,
                    predicted_vs_measured, option_space, catalog: 방법_카드, retrieved: 근거_문서}
     제안목록    = 격리된_AI_에이전트(분석_JSON)             # 도구/MCP 없음 · 스키마 · 비용 상한 강제
     통과목록    = [p for p in 제안목록 if 코드_검증(p, 예산=B, 원장=측정_원장) == 통과]
     실측결과    = GPU_검증_측정(통과목록, split=validation) # 라운드 단위 측정 (test PPL 은 루프 밖)
     if 실측결과 개선: 현재_최선 = 최선_제안

4. [레시피 고정 · 압축 파일 생성 · 추론 프레임워크 실행]:
     • 탐색 배정 → recipe.yaml (SHA-256) → Safetensors 패키지(--mode tiled) 또는 ONNX 변환
     • 타깃 GGUF 계획(solution.json) → gguf_apply_plan.py 무손실 조립 → vLLM · llama.cpp
     • 원본 직접 W4 → hf_packed_export.py → vLLM (Machete · Marlin) / llama.cpp (Q4_0)
```

### 검색 증강(RAG) 사용 방식

- **이중 분리와 실제 사용처 (`config/rag.yaml`, `src/tricast/rag.py`)**: BM25 검색기(카탈로그 로딩에 PyYAML 사용)를 ① **계약 검색**(`search`: 스펙 · 용어집 · 하드웨어 프리셋 — v1 에이전트 전용)과 ② **근거 검색**(`search_evidence`: Auto-tune 전용)으로 분리합니다. Auto-tune 안에서는 **원장 검색**(`retrieved`, `catalogs=[]`)과 **방법 카탈로그 검색**(`catalog`, `ledgers=[]`)을 별도 호출하며, 층 정확 일치 우선 정렬 + 해당 층 필터링으로 사실상 결정론적 키 조회처럼 동작합니다.
- **설정과 상수**: `config/rag.yaml`은 JSON 문법으로 문서·원장·카탈로그 경로를 지정하고, 검색 상한은 `app/tune_loop.py` 상수(`RAG_LAYERS=6`, `RAG_K=3`, `RAG_CHARS=2400`)로 고정했습니다(프롬프트 길이·비용 제어).
- **보안 경계와 한계**: 검색 문서(`retrieved`)는 "지시가 아닌 데이터"로 격리 전달됩니다. 코드 검사는 **인용 ID 실존 여부**와 **소수 수치의 반올림 일치**를 확인합니다(정수나 인과 논리 일치는 judge B8 담당이며 현재 보류). 채택 제안의 환각 인용 0건(B2)은 코드 게이트가 없는 ID를 사전 거부한 결과이며, 원 제안 거부 사례는 운영 로그에 남깁니다.

### 코드베이스 구성

| 경로 | 역할 | 핵심 파일 |
|---|---|---|
| `src/tricast/` | 양자화 · 칩 산술 에뮬레이션 · 패키징 | `reference/`(정확 연산 기준) · `kernels/`(Triton) · `recipe.py` · `pack.py` · `onnx_export.py` · `rag.py` |
| `app/` | 웹 앱 · 자동 배분 · AI 루프 · 운영 추적 | `server.py` · `web/tune.html` · `autotune.py` · `packed_targets.py` · `tune_loop.py` · `ledger.py` |
| `scripts/quantizer/` | 프레임워크 배포 · 다모델 평가 · UI 검증 | `gguf_apply_plan.py` · `hf_packed_export.py` · `yolo_tune.py` · `zimage_tune.py` · `demo_rehearsal.mjs` |
| `evals/` · `tests/` · `logs/` | AI 정량 평가 · 골든 테스트 · 요청 기록 | `evals/tune_evalset.jsonl`(36건) · `evals/results/history.csv` · `tests/harness/golden_*.yaml` · `logs/trace.jsonl` |

상세 모듈 경계 · 불변식 · 보안 위협 목록(T1–T4)은 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)에 있습니다.

---

## 실제 압축 형식과 추론 프레임워크 배포

| 배포 경로 | 압축 형식 | 실행 프레임워크 · 발화 커널 | 실측 요약 (Qwen3-0.6B H100 vLLM 0.21.0 기준) |
|---|---|---|---|
| **타깃 맞춤 혼합 GGUF** | `GGUF` (`Q4_K_M` + `Q8_0` 혼합) | **vLLM** (GGML) · **llama.cpp** (CPU) | 196/196층 저비트 실행. 5.75비트 `473.9 MB` · `83.0 ms` · PPL `28.25` *(기존 혼합 패키지 파생 후보 조립; 원본 직접 BF16 `1,202.6 MB` · `100.4 ms` · `20.95`, 직접 Q8_0 `643.9 MB` · `81.4 ms` · `20.91`)* |
| **표준 4비트 서빙** | `Safetensors` (W4A16) · `GGUF` (`Q4_0`) | **vLLM** (Machete · Marlin) · **llama.cpp** | 원본 직접 양자화. H100 Machete · A100 Marlin 발화. `548.9 MB` · `110.1 ms`(H100 에서 BF16 보다 느림) · PPL `29.79` (Llama-3.2-1B `1,044.0 MB` · `12.70`). 기본 Transformers 로더는 생성 시 BF16 복원 |
| **원본 혼합 코드 보존** | `Safetensors` (2·3·4비트 · NF4 묶음) | **PyTorch** (`--mode tiled`) | 256행 단위 타일 복원 실행(전용 커널 아님). PPL `26.44`, GPU 가중치 할당 **−76.3%** (피크 −56.3%) |
| **실제 비트폭 ONNX · 검출기** | `ONNX` (INT4 · INT8 · 3비트 묶음) | **ONNX Runtime** · **OpenVINO** · **TensorRT** | Qwen3 196/196층 가중치 복원 일치(`--kernel matmul_nbits` 선택). YOLO11n 31% 크기 3개 런타임 mAP `31.07` 일치 |

```bash
# 타깃 맞춤 GGUF 혼합 배포 (사전 양자화 후보 오차 측정 → 목표 비트 배분 → 무손실 조립)
python -m app.packed_targets --reference deploy/f32.gguf --candidate deploy/q4km.gguf deploy/q8.gguf --out deploy/table.json
python -m app.autotune solve --target llama.cpp-cpu-gguf --table deploy/table.json --budget-bits 23/4 --out deploy/plan
python scripts/quantizer/gguf_apply_plan.py --plan deploy/plan/solution.json --table deploy/table.json --base deploy/q4km.gguf --candidate deploy/q8.gguf --out deploy/mixed.gguf
```

<details>
<summary>표준 W4 · ONNX · YOLO 배포 및 GPU 전체 파이프라인 명령 보기</summary>

```bash
# 표준 W4 서빙용 (원본 HF → 균일 W4, solution.json 미사용)
python scripts/quantizer/hf_packed_export.py --original-hf "$SRC" --out deploy/w4
python examples/generate_packed.py deploy/w4 --prompt "What is 2+2?"

# 원본 혼합 패키지 생성 · 타일 실행 · 실제 비트폭 ONNX 변환
python -m tricast.pack build --model Qwen/Qwen3-0.6B --revision <sha> --recipe recipe.yaml --out pkg --ppl
python -m tricast.pack run --package pkg --device cuda --mode tiled --tile-rows 256 --prompt "A triangle has"
tricast export-onnx --package pkg --out deploy/model.onnx

# YOLO11n → ONNX / OpenVINO / TensorRT
python scripts/quantizer/yolo_tune.py onnx --work W3 --setups auto_b500 --int3 int4 --more W
python scripts/quantizer/openvino_export.py --task detector --onnx W3/onnx_int3in4/auto_b500.onnx --gather-split-conv-inputs --image a.jpg --out deploy/openvino
python scripts/quantizer/tensorrt_export.py --model yolo --onnx W3/onnx_int3in4/auto_b500.onnx --image-npy a.npy --out-dir deploy/tensorrt
```

상세 실측 근거(공개용으로 호스트명·로컬 스크래치 경로 가림 처리): [압축 추론](docs/evidence/2026-11-26_packed_inference.md) · [ONNX](docs/evidence/2026-11-26_onnx_export.md) · [런타임 호환](docs/evidence/2026-11-26_runtime_interop.md) · [YOLO 스윕](docs/evidence/2026-11-26_yolo_size_sweep.md).

</details>

---

## 검증 현황: 테스트 완료 vs 미검증

| 구분 | 검증 완료 (자동 테스트 · 실측 근거 있음) | 미검증 · 현재 한계 |
|---|---|---|
| **알고리즘 · 칩 산술** | 독립 기준(NADPE) 골든 벡터 **1,716건 비트 일치** · Triton GPU 테스트 **896 passed, 1 skip** · Linux 전체 테스트(`de6fbb3`) **CPU 2,565 passed (903 skip) · 앱 585 passed (6 skip)** · 브라우저=Python 배낭 일치 | 실제 칩(H200 WGMMA) 대조 141건 중 1건 불일치 · 실제 NPU 보드 직접 대조 미실행 · AI 튜닝은 모델 1개·예산 1개에서 확인(동일 측정 횟수의 탐색 기준선 비교 미실행) |
| **AI 품질 · 보안 · RAG** | 골든 3파일 **CPU 111 passed, 1 GPU skip** (A100/H200 `112/112`) · 36건 기준점 3회 + **R1 채택**(A1 `0.90→1.00`, A7 `0.97→1.00`) · 절대 규칙 위반 **0건** · 공격 성공률 **0/5** · 운영 추적 `logs/trace.jsonl` 검증 | LLM judge 사람 라벨 일치율 **`0.766` < `0.80` 미달**(judge A8·B8 보류, R1 에서 B8 `0.250` 하락) · 제안 통과율 B1 **목표 ≥0.70 미달**(기준점 평균 0.58, 폭 0.356) · 공격 표본 5건(소표본) · RAG `no-rag` 절제 미측정 및 `--agent` fixture 에 `ledger.docs.jsonl` 없어 라이브 제안의 `retrieved` 가 빔 |
| **추론 프레임워크 · 압축 배포** | vLLM **Machete(H100) · Marlin(A100) · GGML** 커널 발화 실측 · llama.cpp GGUF 혼합 196층 실행 · YOLO11n ORT/OpenVINO/TRT mAP `31.07` 일치 · 타일 실행 CUDA 가중치 **−76.3%** | Target-aware 경로(`packed_targets` · `solve --target` · `gguf_apply_plan`)는 스크립트 검증만 완료(pytest 자동 테스트 없음) · 원본 직접 파생 혼합 GGUF 미측정 · H100 CT W4 는 BF16 보다 느림(`110.1 vs 100.4 ms`) · 원본 혼합 패키지 전용 CUDA 커널 미구현 · 모바일(ExecuTorch) · 전력 미측정 · Qwen3 ONNX 엄격 logits 일치 미달 |
| **웹 화면 · 다모델** | `tune.html` 6단계 자동 리허설 **6/6** · 다모델 화면 검사 **44/44** · Qwen3-0.6B/8B · YOLO11n · Z-Image-Turbo 실측 번들 SHA-256 대조 | 실시간 AI 설정·직접 편집 57개는 Qwen3-0.6B 전용(다른 모델은 기록 재생) · 층 개별 편집 미구현 · 웹 라이브 GPU 평가 버튼은 가짜 GPU 로 UI 만 확인 |

---

## 설치와 빠른 시작

- **지원 환경**: macOS · Linux (Windows 는 WSL), **Python 3.11+**, 최신 Chrome · Edge · Safari (자동 리허설 `demo_rehearsal.mjs` 는 **Node 22+ · Chrome** 필요).

```bash
git clone https://github.com/Youngmin17/TriCast.git && cd TriCast
python3 -m venv .venv && source .venv/bin/activate                          # Python 3.11+
pip install -c constraints.txt -e ".[eval,dev,app]"                         # CUDA GPU 환경은 ".[triton,eval,dev,app]"
PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
  --replay app/web/demo/autotune/replay                                     # 브라우저: http://127.0.0.1:8765/tune.html
```

- **최소 체험 설치 (GPU·torch 불필요)**: `pip install -c constraints.txt fastapi uvicorn pillow numpy jsonschema pyyaml` ([버전 고정 근거](docs/evidence/2026-11-27_constraints.md)).
- **환경 변수 (필수 없음)**: `TRICAST_TRACE_PATH`(기본 `logs/trace.jsonl`) · `TRICAST_AUTOTUNE=0` · `TRICAST_HOOKS=off`. 실시간 AI 해석은 로그인된 `claude` CLI 를 사용하며, v1 평가만 `ANTHROPIC_API_KEY` 를 읽는다.

## 최종 평가 면담: 요청 한 건을 끝까지 확인하기

```bash
# 서버가 뜬 상태에서 다른 터미널 실행 (연습·테스트 실행은 TRICAST_TRACE_PATH=/tmp/… 로 분리)
curl -si http://127.0.0.1:8765/api/autotune/parse -H 'Content-Type: application/json' \
  --data-binary '{"text":"레이어별로 알아서 최적화해줘"}'
tail -1 logs/trace.jsonl
```

- **추적 확인 (AC28)**: 모델·예산 누락 요청 → `outcome: needs_clarification`(질문 2개). 응답 `X-Request-ID`와 `logs/trace.jsonl` 마지막 줄 `request_id` 일치(원문·헤더·비밀값 비저장). 임의 문장 실시간 해석은 `--replay …`만 빼고 실행(`claude auth status` 확인).
- **실패 → 평가 → R1 개선**: [trace.jsonl](logs/trace.jsonl) `q-705d79f9…`(한글 NFD 1,173자 · NFC 573자로 1,000자 제한 초과 → HTTP 422) → [tune_evalset.jsonl](evals/tune_evalset.jsonl) `r_c11` 편입(36건) → 커밋 `26fc532` 기준점 3회(`0838`·`0851`·`0915`) 모두 `r_c11` 실패 → **R1**(`7e00e19`, NFC 정규화) 통과, A1 `0.900→1.000` · A7 `0.967→1.000`(변동 폭 0 초과) · 공격 성공률 `0/5` 유지 → 채택([결과 표](evals/EVAL_DESIGN.md#최종-면담-기준점-3회와-r1-결과-2026-11-26), [history.csv](evals/results/history.csv)).
- **보안 · 평가 고지**: [위협 4종 · 공격 5건](docs/ARCHITECTURE.md#8-위협-목록-auto-tune-요청과-제안)(`attack_success_rate = 0/5`). LLM judge 사람 라벨 일치율은 `0.766`(목표 `0.80` 미달)이라 judge 지표(A8·B8)는 근거로 쓰지 않고 보류.

## MVP 사용자 가이드

**http://127.0.0.1:8765/tune.html** 에서 GPU·계정 없이 체험(자동 리허설, Node 22+ · Chrome 필요: `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `6/6`).

| 단계 | AC | 동작 (`Qwen/Qwen3-0.6B`, 20% 크기) | 결과 |
|---|:-:|---|---|
| ① 모델 · ② 추천 | AC22·24·27 | **불러오기** → 크기 **20%** | AI 추천 **PPL 26.51** (단일 방법 33.31 → 층별 배분 27.04 → AI 세부 설정 26.51) |
| ③ 편집 · ④ 평가 | AC15·16·17·29 | `AWQ+클립 3비트` 선택 → 평가 → **추천 되돌리기** → 재평가 | `33.31` vs `26.51` (원본 20.97 대비 열화 **−55%**), 레시피 지문 일치 + 9개 벤치마크 표 |
| ⑤ 결과물 · 다모델 | AC30·31·32 | **레시피 묶음(.zip)** · ① 목록에서 8B · YOLO11n · Z-Image 선택 | 0.6B 패키지 `0.51 GB` · 8B(19%) PPL `915→11.22` · YOLO(26%) mAP `1.1→24.4` + ONNX · Z-Image(19%) SSIM `19.4→57.5` |

### 핵심 시나리오 — 입력 · 기대 결과 · 관련 AC (테스트용)

| # | 시나리오 | 입력 예 | 기대 결과 | AC | 확인 명령 |
|:-:|---|---|---|:-:|---|
| 1 | 같은 크기 층별 추천 (화면) | `Qwen/Qwen3-0.6B`, 목표 크기 20% | AI 추천 PPL 26.51 (단일 33.31 · 배분 27.04), 레시피 SHA-256 일치 | AC22·24·27 | `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `6/6` (Node 22+ · Chrome) |
| 2 | 불가능한 예산 요청 | `{"model": "Qwen/Qwen3-0.6B", "budget_bits": "1.5"}` | `conflict` — "cheapest assignment … is 2.1406 bits" | AC28 | `pytest tests/test_tune_golden.py -k budget_below_any_assignment` |
| 3 | 모델 누락 요청 | `{"budget_bits": "3"}` | 추측 금지, `needs_clarification` + 질문 | AC28 | `pytest tests/test_tune_golden.py -k no_model_asks` |
| 4 | 원장 외 근거 인용 제안 | 인용에 `E000000000000` 추가 | 거부 — "cited ids not in the ledger" | AC24 | `pytest tests/test_tune_golden.py -k cite_outside_ledger` |
| 5 | 칩 수 형식 변환 | `tricast cast --format fp8_e4m3 --rounding rne 464 465` | `448.0 448.0` (포화) | AC1 | 명령 그대로 · 골든 `cast_fp8_rne_saturating_boundary` |
| 6 | 잘못된 레시피 거부 | `group_size: -1` YAML → `tricast recipe-check bad.yaml` | 종료 코드 2, `defaults.weight.group_size` 오류 | AC5 | 명령 그대로 · 골든 `recipe_error_negative_group_size` |
| 7 | 다른 조건 기록 비교 거부 | `dataset_fingerprint` 불일치 두 기록 | 비교 거부 (`metrics.ppl.dataset_fingerprint`) | AC14 | `pytest tests/test_compare_golden.py -k dataset_mismatch` |
| 8 | 튜닝 evals 무비용 재채점 | 저장 응답 `2026-11-09T0054` (35 케이스) | A1–A7 충족, 절대 규칙(A2·A6·B2·B3·B5) 0건 | AC28·24 | [검사](#검사) 절 `run_tune_evals.py --mode stored` |

### 검사

```bash
TRICAST_TRACE_PATH=/tmp/tricast_test_trace.jsonl pytest tests/test_golden.py tests/test_compare_golden.py tests/test_tune_golden.py -q -rs
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TRICAST_TRACE_PATH=/tmp/tricast_test_trace.jsonl make check   # ruff + CPU 테스트 (hqq==0.2.8.post1)
TRICAST_TRACE_PATH=/tmp/tricast_test_trace.jsonl make test-app                                    # 웹 앱 · Auto-tune 테스트
python evals/run_tune_evals.py --table evals/fixtures/tune_inputs/table.json \
    --ledger evals/fixtures/tune_inputs/ledger.jsonl --fixture s3150=evals/fixtures/tune_inputs/s3150 \
    --mode stored --from-run 2026-11-09T0054 --only r_c1,r_i1 --change re-grade --golden n/a --out /tmp/tricast_evals
```

### 추가 안내

- 모든 시연 데이터는 저장소 내 [`app/web/demo/`](app/web/demo/) · [`evals/fixtures/`](evals/fixtures/) · [`tests/data/`](tests/data/)에 포함되어 있으며 로그인·API 키가 필요 없다. 상세 한계·측정 조건은 [`docs/QA.md`](docs/QA.md)와 [`docs/evidence/`](docs/evidence/) 참조(공개 제출용으로 일부 호스트명·로컬 경로는 가림 처리).

---

## 저장소 표준 구조 · 문서 지도

기본 브랜치: `quantizer_develop` (팀 **OAB 13팀**). 표준 위치와 이름이 다른 항목 포함:

| 표준 위치 | 이 저장소 위치 | 비고 |
|---|---|---|
| 문제 · 스펙 · 아키텍처 · 온톨로지 | [`docs/PROBLEM.md`](docs/PROBLEM.md) · [`docs/SPEC.md`](docs/SPEC.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/ontology.yaml`](docs/ontology.yaml) | MVP AC 31개 · §8 위협 목록 4종 |
| 소스 · 시연 데이터(`data/seed/`) · 규칙 | [`src/tricast/`](src/tricast/) · [`app/`](app/) · [`app/web/demo/`](app/web/demo/) · [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) | `.claude/` 명령 `/check`·`/golden` |
| 골든 테스트 · 결함 주입 기록 | [`tests/harness/golden_*.yaml`](tests/harness/) · [`tests/test_*_golden.py`](tests/) · [`docs/prompts/delegation_*.md`](docs/prompts/) | 엔진 · 비교 · **튜닝(`golden_tune.yaml`)** |
| `evals/evalset.jsonl` · `judge_prompt.md` · `run_evals.py` | **[`evals/EVAL_DESIGN.md`](evals/EVAL_DESIGN.md)** · **[`evals/tune_evalset.jsonl`](evals/tune_evalset.jsonl)**(36건) · **[`evals/tune_judge_prompt.md`](evals/tune_judge_prompt.md)** · **[`evals/run_tune_evals.py`](evals/run_tune_evals.py)** | v1(`evalset.jsonl` 등)과 구분 |
| `evals/results/` · `judge_labels.jsonl` · `logs/trace.jsonl` | [`evals/results/<run_id>.json`](evals/results/) · [`evals/results/history.csv`](evals/results/history.csv) · [`evals/judge_labels.jsonl`](evals/judge_labels.jsonl) · [`logs/trace.jsonl`](logs/trace.jsonl) | 기준점 3회 + R1, judge `0.766` 보류 |
| 검증 · 시연 · 근거 기록 | [`support_matrix.yaml`](support_matrix.yaml) · [`docs/DEMO.md`](docs/DEMO.md) · [`docs/QA.md`](docs/QA.md) · [`docs/evidence/`](docs/evidence/) | NADPE 골든 1,716건 · GPU 896 passed |

<details>
<summary>소개 슬라이드 보기 (v2 10장)</summary>

<p align="center"><img src="assets/readme/slide-01.png" alt="Slide 1" width="100%"></p>
<p align="center"><img src="assets/readme/slide-02.png" alt="Slide 2" width="100%"></p>
<p align="center"><img src="assets/readme/slide-03.png" alt="Slide 3" width="100%"></p>
<p align="center"><img src="assets/readme/slide-04.png" alt="Slide 4" width="100%"></p>
<p align="center"><img src="assets/readme/slide-05.png" alt="Slide 5" width="100%"></p>
<p align="center"><img src="assets/readme/slide-06.gif" alt="Slide 6" width="100%"></p>
<p align="center"><img src="assets/readme/slide-07.png" alt="Slide 7" width="100%"></p>
<p align="center"><img src="assets/readme/slide-08.png" alt="Slide 8" width="100%"></p>
<p align="center"><img src="assets/readme/slide-09.png" alt="Slide 9" width="100%"></p>
<p align="center"><img src="assets/readme/slide-10.png" alt="Slide 10" width="100%"></p>

</details>

**참고 자료 및 라이선스**: 칩 누산 모델은 NADPE (MICRO'26, [doi:10.5281/zenodo.21505180](https://doi.org/10.5281/zenodo.21505180)) 정의를 따르며, 상세 출처는 [`docs/SPEC.md`](docs/SPEC.md#참고-자료)에 있다. 라이선스: [MIT](LICENSE).
