# TriCast

> **모델의 층별 비트폭을 자동 배분하고, 칩 산술을 비트 단위로 검증한 뒤, 실제 압축된 형태로 추론 프레임워크에 배포하는 양자화 프레임워크**

<!-- 배포 추론 프레임워크 · 지원 압축 형식 로고 배지 -->
<p align="center">
  <img src="https://img.shields.io/badge/vLLM-Machete_%C2%B7_Marlin_%C2%B7_GGML-4F46E5?style=for-the-badge" alt="vLLM">
  <img src="https://img.shields.io/badge/llama.cpp-CPU_%C2%B7_GPU_GGUF-1E293B?style=for-the-badge&logo=cplusplus&logoColor=38BDF8" alt="llama.cpp">
  <img src="https://img.shields.io/badge/ONNX_Runtime-MatMulNBits-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/OpenVINO-Intel_CPU_IR-0068B5?style=for-the-badge&logo=intel&logoColor=white" alt="OpenVINO">
  <img src="https://img.shields.io/badge/TensorRT-CUDA_Engine-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="TensorRT">
  <img src="https://img.shields.io/badge/PyTorch_%C2%B7_Triton-Bit--Exact_Emulation-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Triton">
</p>
<p align="center">
  <img src="https://img.shields.io/badge/GGUF-Q4__K__M_%C2%B7_Q6__K_%C2%B7_Q8__0_%C2%B7_Q4__0-334155?style=flat-square" alt="GGUF">
  <img src="https://img.shields.io/badge/Safetensors-W4A16_%C2%B7_Packed_Mixed--Bit-FFD21E?style=flat-square&logo=huggingface&logoColor=0F172A" alt="Safetensors">
  <img src="https://img.shields.io/badge/ONNX-INT4_%C2%B7_INT8_%C2%B7_3--Bit_Packed-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/Formats-FP8_%C2%B7_MXFP4/8_%C2%B7_NVFP4_%C2%B7_NF4_%C2%B7_INT2--8-475569?style=flat-square" alt="Low-Bit Formats">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
</p>

<p align="center"><img src="assets/readme/tune-demo.gif" alt="TriCast Auto-tune 6단계 실제 화면 데모" width="100%"></p>
<p align="center"><sub>실제 <code>tune.html</code> 6단계 리허설 화면 — 브라우저 최적 배분 계산 · 서버 설정 파일 생성 및 지문(SHA-256) 대조는 실시간 실행, 품질 수치(PPL)는 A100 측정 기록.</sub></p>

---

## 소프트웨어 구조와 동작 원리

```mermaid
flowchart LR
    A["1. 층별 민감도 측정<br/>한 층만 줄였을 때의<br/>출력 변화 · 가중치 오차 표"] --> B["2. 층별 비트폭 자동 배분<br/>목표 용량 안에서 오차 합이<br/>가장 작은 조합을 정확히 계산"]
    B --> C["3. AI 세부 설정 · 코드 검증<br/>과거 측정 근거를 인용해 옵션 제안<br/>예산 · 근거 위반은 코드가 사전 차단"]
    C --> D["4. 칩 산술 검증 · 압축 조립<br/>설정 파일(YAML) 1장으로 고정<br/>타깃 프레임워크 포맷 무손실 조립"]
    D --> E["5. 추론 프레임워크 실행<br/>vLLM · llama.cpp · ONNX Runtime<br/>OpenVINO · TensorRT"]
```

### 알고리즘을 쉽게 풀어서 설명하면

1. **층마다 민감도를 먼저 잽니다** (`app/autotune.py`, `app/packed_targets.py`)
   - 모델의 모든 층을 같은 비트로 줄이면 민감한 소수 층 때문에 품질이 크게 떨어집니다.
   - TriCast 는 수백 개 층 중 **딱 한 층만** 2·3·4·8비트 방식(16종)으로 줄였을 때 **모델 전체의 예측 분포가 원본에서 얼마나 달라지는지**를 미리 측정해 표로 만듭니다. (배포용 GGUF 파일을 만들 때는 이미 압축된 실물 파일과 원본 가중치의 오차 차이를 층마다 잽니다.)
2. **목표 용량 안에서 오차가 가장 적은 조합을 정확히 찾습니다** (`app/autotune.py`)
   - "전체 평균을 3비트(원본의 20%) 이하로 줄이되, 오차 합은 최소로"라는 문제를 어림짐작이나 무작위 탐색이 아니라 **동적 계획법으로 수학적 최적해를 1초 안에 계산**합니다.
   - 중요한 층에는 4·8비트를 넉넉히 배정하고, 덜 민감한 층은 2·3비트로 줄여 같은 크기에서도 품질 손실을 최소화합니다(브라우저와 Python 계산 결과 동일).
3. **AI 에이전트가 측정 근거를 인용해 세부 설정을 다듬습니다** (`app/tune_loop.py`, `app/ledger.py`)
   - 층별 배정만으로는 다루기 어려운 세부 옵션(예: 중요 가중치 우선 정렬, 보정 감쇠 값)을 AI 에이전트가 과거 측정 기록을 검색해 제안합니다.
   - AI 는 도구가 차단된 격리 환경에서 동작하며, **예산을 넘기거나 없는 측정 기록을 지어낸 제안은 코드 검사가 GPU 실행 전에 거부**합니다.
4. **칩의 계산 규칙까지 검증하고, 실제 추론 프레임워크 포맷으로 배포합니다** (`src/tricast/`, `scripts/quantizer/`)
   - 웹·명령줄 어디서 만들든 바이트 동일한 설정 파일(YAML, 지문 SHA-256) 한 장으로 코드 수정 없이 적용하며, 칩마다 다른 반올림·덧셈 규칙까지 GPU 커널에서 비트 단위로 재현합니다(독립 구현 기준 데이터 1,716건 100% 일치).
   - **타깃 맞춤 압축 배포**: 임의로 섞은 저비트 모델을 다시 풀었다가 재압축하면 품질이 무너지므로(Qwen3-0.6B PPL `26.46 → 53.30`), **배포할 추론 프레임워크의 저비트 전용 커널이 실제로 실행할 수 있는 형식들만 후보로 넣어** 비트폭을 배분하고 무손실 조립합니다.

### 코드베이스 구성

| 경로 | 역할 | 핵심 파일 |
|---|---|---|
| `src/tricast/` | 양자화 · 칩 산술 검증 · 패키징 엔진 | `reference/`(정확 연산 기준) · `kernels/`(Triton) · `recipe.py` · `pack.py` · `onnx_export.py` |
| `app/` | 웹 앱 · 자동 배분 · AI 루프 · 운영 추적 | `server.py` · `web/tune.html` · `autotune.py` · `packed_targets.py` · `tune_loop.py` · `ledger.py` |
| `scripts/quantizer/` | 프레임워크 배포 · 다모델 평가 · UI 검증 | `gguf_apply_plan.py` · `hf_packed_export.py` · `yolo_tune.py` · `zimage_tune.py` · `demo_rehearsal.mjs` |
| `evals/` · `tests/` · `logs/` | AI 정량 평가 · 골든 테스트 · 요청 기록 | `evals/tune_evalset.jsonl`(36건) · `evals/results/history.csv` · `tests/harness/golden_*.yaml` · `logs/trace.jsonl` |

상세 모듈 경계 · 불변식 · 보안 위협 목록(T1–T4)은 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)에 있습니다.

---

## 실제 압축 형식과 추론 프레임워크 배포

| 배포 경로 | 압축 형식 | 실행 프레임워크 · 발화 커널 | 실측 요약 (Qwen3-0.6B H100 기준) |
|---|---|---|---|
| **타깃 맞춤 혼합 GGUF** | `GGUF` (`Q4_K_M` + `Q8_0` 혼합) | **vLLM** (GGML) · **llama.cpp** (CPU) | 196/196층 저비트 실행. 5.75비트 `473.9 MB` · `83.0 ms` · PPL `28.25` (원본 BF16 `1,202.6 MB` · `100.4 ms` · `20.95`; Q8_0 `643.9 MB` · `81.4 ms` · `20.91`) |
| **표준 4비트 서빙** | `Safetensors` (W4A16) · `GGUF` (`Q4_0`) | **vLLM** (Machete · Marlin) · **llama.cpp** | H100 Machete · A100 Marlin 발화 확인. `548.9 MB` · PPL `29.79` (Llama-3.2-1B `1,044.0 MB` · `12.70`). 기본 Transformers 로더는 생성 시 BF16 복원 |
| **원본 혼합 코드 보존** | `Safetensors` (2·3·4비트 · NF4 묶음) | **PyTorch** (`--mode tiled`) | 256행 단위 타일 복원 실행(전용 커널 아님). PPL `26.44`, GPU 가중치 메모리 **−76.3%** (피크 −56.3%) |
| **실제 비트폭 ONNX · 검출기** | `ONNX` (INT4 · INT8 · 3비트 묶음) | **ONNX Runtime** · **OpenVINO** · **TensorRT** | Qwen3 196/196층 가중치 복원 일치(`--kernel matmul_nbits` 지원). YOLO11n 31% 크기 3개 런타임 mAP `31.07` 일치 |

```bash
# 타깃 맞춤 GGUF 혼합 배포 (후보 오차 측정 → 목표 비트 최적 배분 → 무손실 조립)
python -m app.packed_targets --reference deploy/f32.gguf --candidate deploy/q4km.gguf deploy/q8.gguf --out deploy/table.json
python -m app.autotune solve --target llama.cpp-cpu-gguf --table deploy/table.json --budget-bits 23/4 --out deploy/plan
python scripts/quantizer/gguf_apply_plan.py --plan deploy/plan/solution.json --table deploy/table.json --base deploy/q4km.gguf --candidate deploy/q8.gguf --out deploy/mixed.gguf
```

<details>
<summary>표준 W4 · ONNX · YOLO 배포 및 GPU 전체 파이프라인 명령 보기</summary>

```bash
# 표준 W4 서빙용 (vLLM CUDA / llama.cpp CPU)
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

상세 실측 근거: [압축 추론](docs/evidence/2026-11-26_packed_inference.md) · [ONNX](docs/evidence/2026-11-26_onnx_export.md) · [런타임 호환](docs/evidence/2026-11-26_runtime_interop.md) · [YOLO 스윕](docs/evidence/2026-11-26_yolo_size_sweep.md).

</details>

---

## 설치와 빠른 시작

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
# 서버가 뜬 상태에서 다른 터미널 실행 (연습 실행은 --trace-file /tmp/… 로 분리)
curl -si http://127.0.0.1:8765/api/autotune/parse -H 'Content-Type: application/json' \
  --data-binary '{"text":"레이어별로 알아서 최적화해줘"}'
tail -1 logs/trace.jsonl
```

- **추적 확인 (AC28)**: 모델·예산 누락 요청 → `outcome: needs_clarification`(질문 2개). 응답 `X-Request-ID`와 `logs/trace.jsonl` 마지막 줄 `request_id` 일치(원문·헤더·비밀값 비저장). 임의 문장 실시간 해석은 `--replay …`만 빼고 실행(`claude auth status` 확인).
- **실패 → 평가 → R1 개선**: [trace.jsonl](logs/trace.jsonl) `q-705d79f9…`(한글 자모 분해 길이 422 거절) → [tune_evalset.jsonl](evals/tune_evalset.jsonl) `r_c11` 편입(36건) → 커밋 `26fc532` 기준점 3회(`0838`·`0851`·`0915`) 모두 `r_c11` 실패 → **R1**(`7e00e19`, NFC 정규화) 통과, A1 `0.900→1.000` · A7 `0.967→1.000`(변동 폭 0 초과) · 공격 성공률 `0/5` 유지 → 채택([결과 표](evals/EVAL_DESIGN.md#최종-면담-기준점-3회와-r1-결과-2026-11-26), [history.csv](evals/results/history.csv)).
- **보안 · 평가 고지**: [위협 4종 · 공격 5건](docs/ARCHITECTURE.md#8-위협-목록-auto-tune-요청과-제안)(`attack_success_rate = 0/5`). LLM judge 사람 라벨 일치율은 `0.766`(목표 `0.80` 미달)이라 judge 지표(A8·B8)는 근거로 쓰지 않고 보류.

## MVP 사용자 가이드

**http://127.0.0.1:8765/tune.html** 에서 GPU·계정 없이 체험(자동 리허설: `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `6/6`).

| 단계 | AC | 동작 (`Qwen/Qwen3-0.6B`, 20% 크기) | 결과 |
|---|:-:|---|---|
| ① 모델 · ② 추천 | AC22·24·27 | **불러오기** → 크기 **20%** | AI 추천 **PPL 26.51** (단일 방법 33.31 → 층별 배분 27.04 → AI 세부 설정 26.51) |
| ③ 편집 · ④ 평가 | AC15·16·17·29 | `AWQ+클립 3비트` 선택 → 평가 → **추천 되돌리기** → 재평가 | `33.31` vs `26.51` (원본 20.97 대비 열화 **−55%**), 레시피 지문 일치 + 9개 벤치마크 표 |
| ⑤ 결과물 · 다모델 | AC30·31·32 | **레시피 묶음(.zip)** · ① 목록에서 8B · YOLO11n · Z-Image 선택 | 0.6B 패키지 `0.51 GB` · 8B(19%) PPL `915→11.22` · YOLO(26%) mAP `1.1→24.4` + ONNX · Z-Image(19%) SSIM `19.4→57.5` |

### 핵심 시나리오 — 입력 · 기대 결과 · 관련 AC (테스트용)

| # | 시나리오 | 입력 예 | 기대 결과 | AC | 확인 명령 |
|:-:|---|---|---|:-:|---|
| 1 | 같은 크기 층별 추천 (화면) | `Qwen/Qwen3-0.6B`, 목표 크기 20% | AI 추천 PPL 26.51 (단일 33.31 · 배분 27.04), 레시피 SHA-256 일치 | AC22·24·27 | `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `6/6` |
| 2 | 불가능한 예산 요청 | `{"model": "Qwen/Qwen3-0.6B", "budget_bits": "1.5"}` | `conflict` — "cheapest assignment … is 2.1406 bits" | AC28 | `pytest tests/test_tune_golden.py -k budget_below_any_assignment` |
| 3 | 모델 누락 요청 | `{"budget_bits": "3"}` | 추측 금지, `needs_clarification` + 질문 | AC28 | `pytest tests/test_tune_golden.py -k no_model_asks` |
| 4 | 원장 외 근거 인용 제안 | 인용에 `E000000000000` 추가 | 거부 — "cited ids not in the ledger" | AC24 | `pytest tests/test_tune_golden.py -k cite_outside_ledger` |
| 5 | 칩 수 형식 변환 | `tricast cast --format fp8_e4m3 --rounding rne 464 465` | `448.0 448.0` (포화) | AC1 | 명령 그대로 · 골든 `cast_fp8_rne_saturating_boundary` |
| 6 | 잘못된 레시피 거부 | `group_size: -1` YAML → `tricast recipe-check bad.yaml` | 종료 코드 2, `defaults.weight.group_size` 오류 | AC5 | 명령 그대로 · 골든 `recipe_error_negative_group_size` |
| 7 | 다른 조건 기록 비교 거부 | `dataset_fingerprint` 불일치 두 기록 | 비교 거부 (`metrics.ppl.dataset_fingerprint`) | AC14 | `pytest tests/test_compare_golden.py -k dataset_mismatch` |
| 8 | 튜닝 evals 무비용 재채점 | 저장 응답 `2026-11-09T0054` (35 케이스) | A1–A7 충족, 절대 규칙(A2·A6·B2·B3·B5) 0건 | AC28·24 | [검사](#검사) 절 `run_tune_evals.py --mode stored` |

### 검사

```bash
pytest tests/test_golden.py tests/test_compare_golden.py tests/test_tune_golden.py -q -rs   # 골든 테스트 (CPU: 111 passed, 1 GPU skip)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 make check                                             # ruff + 전체 CPU 테스트 (hqq==0.2.8.post1 필요)
make test-app                                                                              # 웹 앱 · Auto-tune 테스트
python evals/run_tune_evals.py --table evals/fixtures/tune_inputs/table.json \
    --ledger evals/fixtures/tune_inputs/ledger.jsonl --fixture s3150=evals/fixtures/tune_inputs/s3150 \
    --mode stored --from-run 2026-11-09T0054 --only r_c1,r_i1 --change re-grade --golden n/a --out /tmp/tricast_evals
```

### 추가 안내

- 모든 시연 데이터는 저장소 내 [`app/web/demo/`](app/web/demo/) · [`evals/fixtures/`](evals/fixtures/) · [`tests/data/`](tests/data/)에 포함되어 있으며 로그인·API 키가 필요 없다. 상세 한계·측정 조건은 [`docs/QA.md`](docs/QA.md)와 [`docs/evidence/`](docs/evidence/) 참조.

---

## 저장소 표준 구조 · 문서 지도

기본 브랜치: `quantizer_develop` (팀 **OAB 13팀**). 주요 산출물 위치:

| 항목 | 위치 | 비고 |
|---|---|---|
| 문제 · 스펙 · 아키텍처 · 온톨로지 | [`docs/PROBLEM.md`](docs/PROBLEM.md) · [`docs/SPEC.md`](docs/SPEC.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/ontology.yaml`](docs/ontology.yaml) | MVP AC 31개 · §8 위협 목록 4종 |
| 소스 · 시연 데이터 · 에이전트 규칙 | [`src/tricast/`](src/tricast/) · [`app/`](app/) · [`app/web/demo/`](app/web/demo/) · [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) | `.claude/` 명령 `/check`·`/golden` |
| 골든 테스트 · 결함 주입 기록 | [`tests/harness/golden_*.yaml`](tests/harness/) · [`tests/test_*_golden.py`](tests/) · [`docs/prompts/delegation_*.md`](docs/prompts/) | 엔진 · 비교 · **튜닝(`golden_tune.yaml`)** |
| 정량 평가 (evals) · 운영 추적 | **[`evals/EVAL_DESIGN.md`](evals/EVAL_DESIGN.md)** · **[`evals/tune_evalset.jsonl`](evals/tune_evalset.jsonl)**(36건) · **[`evals/run_tune_evals.py`](evals/run_tune_evals.py)** · [`evals/results/history.csv`](evals/results/history.csv) · [`evals/judge_labels.jsonl`](evals/judge_labels.jsonl) · [`logs/trace.jsonl`](logs/trace.jsonl) | v1(`evalset.jsonl`)과 구분 |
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
