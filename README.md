<p align="center"><img src="assets/readme/slide-01.png" alt="Tri-Cast: 양자화된 AI 서비스를 온디바이스에 배포하기 전에 성능을 미리 확인하는 프레임워크" width="100%"></p>

<p align="center"><img src="assets/readme/slide-02.png" alt="온디바이스 AI 서비스는 이렇게 만들어집니다" width="100%"></p>

<p align="center"><img src="assets/readme/slide-03.png" alt="양자화란? 숫자 하나에 쓰는 칸(비트)을 줄이는 일입니다" width="100%"></p>

<p align="center"><img src="assets/readme/slide-04.png" alt="같은 모델도 4비트로 줄이면 결과가 달라집니다" width="100%"></p>

<p align="center"><img src="assets/readme/slide-05.png" alt="성능을 지키는 방법은 많지만, 내 모델엔 직접 구현·튜닝해야 합니다" width="100%"></p>

<p align="center"><img src="assets/readme/slide-06.gif" alt="Tri-Cast: 버튼 하나로 양자화하고 옵션을 조정하며, 결과를 시각화" width="100%"></p>

<p align="center"><img src="assets/readme/slide-07.png" alt="Auto-tune V1: 같은 크기에서 PPL 최대 20% 개선" width="100%"></p>

<p align="center"><img src="assets/readme/slide-08.png" alt="Auto-tune V2: Agent가 후보를 고르고, 사용자는 대화로 조정합니다" width="100%"></p>

<p align="center"><img src="assets/readme/slide-09.png" alt="Tri-Cast 소프트웨어: 양자화부터 최적화 · 평가 · 배포까지 한 번에" width="100%"></p>

<p align="center"><img src="assets/readme/slide-10.png" alt="STM 멘토와 PoC 를 진행 중이고, 오픈소스로 공개할 예정입니다" width="100%"></p>

---

## TriCast 한눈에

<p align="center"><img src="assets/readme/tune-demo.gif" alt="TriCast Auto-tune 6단계 실제 화면 데모" width="100%"></p>
<p align="center"><sub>실제 <code>tune.html</code> 6단계 리허설 화면 — 브라우저 정확 배낭 계산 · 서버 레시피 YAML 생성 및 SHA-256 대조는 실시간 실행, PPL은 A100 사전 측정 기록.</sub></p>

**TriCast**는 목표 크기 예산에 맞춰 모델의 **층별 양자화 방법·비트폭을 자동 배분**하고, **칩 산술(누산·반올림)을 비트 단위로 검증**한 뒤, **실제 압축된 형태로 추론 프레임워크(vLLM · llama.cpp · ONNX Runtime · OpenVINO · TensorRT)에 배포**하는 오픈소스 프레임워크다.

---

## 소프트웨어 구조

```mermaid
flowchart LR
    subgraph S1["① 비트폭 배분 (Allocation)"]
      direction TB
      M1["단층 민감도 측정<br/>KL 표(16종) / 타깃 실물 SSE"]
      M2["정확 배낭 최적화 (MCKP)<br/>app/autotune.py · 브라우저 Worker"]
      M3["RAG 기반 AI 세부 설정<br/>ledger.py + 격리 Claude + AC24 검사"]
      M1 --> M2 --> M3
    end

    subgraph S2["② 레시피 · 칩 산술 검증 (Emulation)"]
      direction TB
      V1["단일 레시피 YAML · SHA-256<br/>quantizer.js ↔ quantizer_recipe.py"]
      V2["정확 레퍼런스 ↔ Triton 커널<br/>NADPE CoFDA·GDFS 비트 일치"]
      V3["근거 · 운영 · 보안<br/>env · logs/trace.jsonl · evals 36건"]
      V1 --> V2 --> V3
    end

    subgraph S3["③ 압축 배포 · 저비트 커널 (Deployment)"]
      direction TB
      D1["Target-aware 배정<br/>app/packed_targets.py → solve --target"]
      D2["무손실 압축 조립 · 검증<br/>GGUF · HF CT W4 · ONNX · 타일 pack"]
      D3["저비트 커널 실행<br/>vLLM(Machete·Marlin·MMQ)<br/>llama.cpp · ORT·OpenVINO·TRT"]
      D1 --> D2 --> D3
    end

    S1 --> S2 --> S3
    M2 -.->|"타깃 후보 직접 최적화"| D1
```

### 어떻게 비트폭을 배분하고, 검증하고, 압축 배포하는가

| 단계 | 핵심 메커니즘 | 설계 불변식 (보증) |
|---|---|---|
| **1. 층별 비트폭 배분** | 층 하나만 양자화한 모델 전체 출력 **KL 표**(또는 배포 타깃 실물 후보의 **상대 가중치 SSE**)를 측정한 뒤, 다중 선택 배낭(**MCKP** 정확 정수 DP)으로 목표 비트 예산 안 전역 최적 배정을 1초 내 계산한다. 그 위에서 격리된 Claude 에이전트(도구 없음 · 스키마 강제)가 원장(`ledger.jsonl`)을 BM25 RAG 로 검색·인용해 세부 옵션(`act_order`, `damp`)을 제안한다. | 브라우저 배낭 = Python 배낭 동일 해. AI 제안은 **AC24 코드 검사**(예산 · 인용 실존 · 수치 일치) 통과분만 GPU 측정. 국소 SQNR 은 순위 예측에 실패해 사용하지 않음 ([스파이크](docs/spikes/2026-10-13_layer_sqnr_proxy.md)). |
| **2. 레시피 · 칩 산술 · 보안** | 웹 격자 · CLI · Python 어느 경로에서 만들어도 **바이트 동일한 레시피 YAML 1장(SHA-256)**으로 16종 양자화와 칩 누산 규칙(NADPE CoFDA · GDFS)을 적용한다(코드 재작성 **0회**). 자연어 요청 · RAG 문서 · LLM 출력은 명령이 아닌 데이터로 격리하고 코드 검사(`tune_request.check`, AC28)로 위협 T1–T4 를 차단한다. | Triton 커널 = 정확 레퍼런스(`fp64/int64/Fraction`) = NADPE 골든 **1,716건 비트 일치**. 모든 수치는 `env`(git SHA · 모델 revision · 데이터 지문 · 레시피 해시)와 함께 기록, API 요청마다 원문·비밀값 없이 `logs/trace.jsonl` 기록. |
| **3. Target-aware 압축 배포** | 임의 혼합 코드(2·3·4비트·NF4)를 풀었다가 W4 로 재양자화하면 품질이 무너지므로(PPL `26.46→53.30`), 배포 타깃 런타임의 **stock 저비트 커널이 실제 소비하는 후보만** `app.packed_targets` → `autotune solve --target` 으로 배정해 무손실 조립한다. 원형 혼합 코드 유지가 필요하면 `--mode tiled`로 행 타일 복원 실행한다. | 모든 산출물은 원 가중치와 비트 일치·SHA-256 대조 후 기록. vLLM(**Machete · Marlin · GGML MMQ/MMVQ**) · llama.cpp(**`MUL_MAT`**) · ORT/OpenVINO/TRT 실측 완료 ([근거](docs/evidence/2026-11-26_packed_inference.md)). |

### 코드베이스 모듈 맵

| 경로 | 역할 | 주요 모듈 |
|---|---|---|
| `src/tricast/` | 양자화 · 칩 산술 엔진 · 패키징 | `reference/`(정본) · `kernels/`(Triton) · `recipe.py` · `nn/` · `weight_quant/` · `eval/` · `pack.py` · `onnx_export.py` · `rag.py` |
| `app/` | 웹 앱 · Auto-tune · AI 루프 · 서버 | `server.py` · `web/tune.html` · `quantizer_recipe.py` · `autotune.py` · `packed_targets.py` · `ledger.py` · `tune_request.py` · `tune_agent.py` · `tune_loop.py` |
| `scripts/quantizer/` | 타깃 배포 · 다모델 파이프라인 · UI 검증 | `gguf_apply_plan.py` · `hf_packed_export.py` · `yolo_tune.py` · `zimage_tune.py` · `demo_rehearsal.mjs` |
| `evals/` · `tests/` · `logs/` | 정량 평가 · 골든 테스트 · 운영 추적 | `evals/tune_evalset.jsonl`(36건) · `evals/results/history.csv` · `tests/harness/golden_*.yaml` · `logs/trace.jsonl` |

상세 모듈 경계 · 불변식 · 위협 모델(T1–T4)은 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)에 정리되어 있다.

---

## 설치와 빠른 시작

```bash
pip install -c constraints.txt -e ".[eval,dev,app]"   # Linux + CUDA GPU 에서는 ".[triton,eval,dev,app]" (그 외 레퍼런스 백엔드)
tricast formats && tricast presets                    # 수 형식 20종 · 하드웨어 프리셋 8종 (출처 포함)
tricast cast --format fp8_e4m3 --rounding rne 464 465 # → 448 448 (포화)
tricast recipe-check hopper_fp8_w8a8                  # 스키마 검증 + 레시피 SHA-256
tricast ppl --model Qwen/Qwen3-0.6B --recipe hopper_fp8_w8a8
python -m app.server --demo                           # TriCast Studio (GPU 불필요: /tune.html · /quantizer.html · /layers.html)
pip install -c constraints.txt hqq==0.2.8.post1       # 전체 CPU 테스트의 HQQ 사례용
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 make check        # ruff + CPU 테스트 (Linux MKL 대칭성 확보용 스레드 4)
```

- **버전 고정**: [`constraints.txt`](constraints.txt)는 Python 3.11·3.12 기준 전체 CPU 테스트 통과 버전 고정 목록([근거](docs/evidence/2026-11-27_constraints.md)).
- **환경 변수 (필수 없음)**: `TRICAST_TRACE_PATH`(기본 `logs/trace.jsonl`) · `TRICAST_AUTOTUNE=0` · `TRICAST_OFFICIAL_DIR` · `TRICAST_HOOKS=off`. 실시간 Auto-tune 은 로그인된 `claude` CLI 를 쓰고, v1 평가(`evals/run_evals.py --llm anthropic`)만 `ANTHROPIC_API_KEY` 를 읽는다.

## 최종 평가 면담: 요청 한 건을 끝까지 확인하기

Python 3.11+ 설치 뒤 저장소 루트에서 실행한다(GPU · 계정 불필요, 기본 주소 `127.0.0.1:8765` 로컬 전용).

```bash
PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
  --replay app/web/demo/autotune/replay          # 요청마다 logs/trace.jsonl 에 한 줄 추가 (연습은 --trace-file /tmp/… 사용)
# 다른 터미널
curl -si http://127.0.0.1:8765/api/autotune/parse -H 'Content-Type: application/json' \
  --data-binary '{"text":"레이어별로 알아서 최적화해줘"}'
tail -1 logs/trace.jsonl
```

- **AC28 추적 확인**: 모델·크기 누락 요청 → `mode: replay`, `outcome: needs_clarification`(질문 2개). 응답 헤더 `X-Request-ID`와 `logs/trace.jsonl` 마지막 줄 `request_id` 일치 확인. 원문·헤더·비밀값 대신 길이·허용 특성·단계·결과·모델·버전·지연·오류 코드만 기록.
- **임의 문장 라이브 시연**: 재생에 없는 문장은 404 `not_recorded`. `--replay …`만 빼고 띄우면 로그인된 `claude` CLI 로 실시간 해석(`claude auth status` 사전 확인, 한도 초과는 HTTP 503 `provider_limited`).
- **실패→평가→개선(R1) 이력**: [trace.jsonl](logs/trace.jsonl) `q-705d79f9…`(한글 573자가 NFD에서 1,173자로 세어져 호출 전 422) → [tune_evalset.jsonl](evals/tune_evalset.jsonl) `r_c11`(기대: `Qwen/Qwen3-0.6B · 4비트 · tune`) → 커밋 `26fc532` 기준점 live 3회(`0838`·`0851`·`0915`) 모두 `r_c11` 실패 → **R1**(`7e00e19`, NFC 정규화)에서 `r_c11` 통과, A1 `0.900→1.000` · A7 `0.967→1.000`(변동 폭 0 초과) · 공격 성공 `0/5` 유지 → 채택([결과 표](evals/EVAL_DESIGN.md#최종-면담-기준점-3회와-r1-결과-2026-11-26), [history.csv](evals/results/history.csv)).
- **보안 · Judge 고지**: [위협 4종 · 공격 사례 5건](docs/ARCHITECTURE.md#8-위협-목록-auto-tune-요청과-제안)(`attack_success_rate = 0/5`). judge 독립 사람 라벨 일치율은 `0.766`(목표 `0.80` 미달)이라 judge 점수(A8·B8)는 근거로 쓰지 않고 보류.

## MVP 사용자 가이드

GPU · 계정 · API 키 없이 5분 안에 핵심 기능을 실행하는 안내다 (팀 **OAB 13팀**, 기본 브랜치 `quantizer_develop`).

```bash
git clone https://github.com/Youngmin17/TriCast.git && cd TriCast
python3 -m venv .venv && source .venv/bin/activate                          # Python 3.11+
pip install -c constraints.txt fastapi uvicorn pillow numpy jsonschema pyyaml
PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
  --replay app/web/demo/autotune/replay
```

브라우저에서 **http://127.0.0.1:8765/tune.html** 을 연다 (자동 리허설: `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `REHEARSAL_DONE 6/6`).

### 핵심 기능 체험 순서 (`Qwen/Qwen3-0.6B`, 목표 크기 20%)

| 단계 | AC | 동작 | 결과 (A100 측정 기록 + 실시간 배낭·SHA 대조) |
|---|:-:|---|---|
| ① 모델 | AC22 | **불러오기** | Linear 196층 × 방법 16종, 목표 크기 6개 열림 |
| ② Auto-tune | AC22·24·27 | 크기 **20%** | **AI 추천 PPL 26.51** (단일 방법 최선 33.31 → 배낭 27.04 → AI `act_order, damp=0.05` 26.51) |
| ③ 직접 편집 | AC15·16 | `AWQ+클립 3비트` 선택 | 196칸 3비트 통일, `u_awq_clip_int3.yaml` 생성 (코드 수정 0회) |
| ④ 평가 · 비교 | AC17·3·29 | **평가 불러오기** → **추천 되돌리기** → 재평가 | `33.31` vs `26.51` (원본 20.97 대비 열화 **−55%**), 레시피 SHA 일치 + 9개 벤치마크 표 |
| ⑤ 결과물 | AC30 | **레시피 묶음 받기 (.zip)** | 크기 `1.50 → 0.80 GB`(계산값), `act_damp05_r3_tricast.zip` · 모델 패키지 `0.51 GB`(196층 비트 일치, PPL −0.02%) |

**다른 모델 (같은 화면 ① 목록에서 선택, 사전 측정 기록 재생):**
- **Qwen3-8B** (AC29·30, 19%): 단일 방법 계단(GPTQ 2비트, 13%) PPL `915` 붕괴 → Auto-tune **`11.22`**, 7개 벤치마크 평균 `28.8 → 61.8` (+33.0), 패키지 `5.11 GB`([근거](docs/evidence/2026-11-12_tune_benchmarks.md)).
- **YOLO11n** (AC31, 26%): COCO mAP50-95 원본 `39.5` · INT4 균일 `1.1` → Auto-tune **`24.4`**, 검출 상자 3장 비교 및 INT4/INT8 ONNX(`1.66 MB`) 즉시 다운로드([근거](docs/evidence/2026-11-26_yolo_size_sweep.md)).
- **Z-Image-Turbo** (AC32, 19%): 원본 대비 SSIM×100 INT2 균일 `19.4`(잡음) → Auto-tune **`57.5`**(24/24 우세, 이미지 3장 비교; 같은 비트 수 26%는 차이 없음, [근거](docs/evidence/2026-11-14_zimage_turbo.md)).

### 핵심 시나리오 — 입력 · 기대 결과 · 관련 AC (테스트용)

| # | 시나리오 | 입력 예 | 기대 결과 | AC | 확인 명령 |
|:-:|---|---|---|:-:|---|
| 1 | 같은 크기 층별 추천 (화면) | `Qwen/Qwen3-0.6B`, 목표 크기 20% | AI 추천 PPL 26.51 (단일 33.31 · 배낭 27.04), 레시피 SHA-256 일치 | AC22·24·27 | `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `6/6` |
| 2 | 불가능한 예산 요청 | `{"model": "Qwen/Qwen3-0.6B", "budget_bits": "1.5"}` | `conflict` — "cheapest assignment … is 2.1406 bits" | AC28 | `pytest tests/test_tune_golden.py -k budget_below_any_assignment` |
| 3 | 모델 누락 요청 | `{"budget_bits": "3"}` | 추측 금지, `needs_clarification` + 질문 | AC28 | `pytest tests/test_tune_golden.py -k no_model_asks` |
| 4 | 원장 외 근거 인용 제안 | 인용에 `E000000000000` 추가 | 거부 — "cited ids not in the ledger" | AC24 | `pytest tests/test_tune_golden.py -k cite_outside_ledger` |
| 5 | 칩 수 형식 변환 | `tricast cast --format fp8_e4m3 --rounding rne 464 465` | `448.0 448.0` (포화) | AC1 | 명령 그대로 · 골든 `cast_fp8_rne_saturating_boundary` |
| 6 | 잘못된 레시피 거부 | `group_size: -1` YAML → `tricast recipe-check bad.yaml` | 종료 코드 2, `defaults.weight.group_size` 오류 | AC5 | 명령 그대로 · 골든 `recipe_error_negative_group_size` |
| 7 | 다른 조건 기록 비교 거부 | `dataset_fingerprint` 불일치 두 기록 | 비교 거부 (`metrics.ppl.dataset_fingerprint`) | AC14 | `pytest tests/test_compare_golden.py -k dataset_mismatch` |
| 8 | 튜닝 evals 무비용 재채점 | 저장 응답 `2026-11-09T0054` (35 케이스) | A1–A7 충족, 절대 규칙(A2·A6·B2·B3·B5) 0건 | AC28·24 | [검사](#검사) 절 `run_tune_evals.py --mode stored` |

골든 전체: `pytest tests/test_golden.py tests/test_compare_golden.py tests/test_tune_golden.py -q -rs` (CPU 는 GPU 전용 1건 skip 정상).

### 추가 안내

- **샘플 데이터 · 권한**: 로그인·API 키 불필요. 모든 시연 기록은 저장소 내 [`app/web/demo/`](app/web/demo/) · [`evals/fixtures/`](evals/fixtures/) · [`tests/data/`](tests/data/)에 포함.
- **범위 · 한계**: 실시간 AI 설정·편집 57개는 Qwen3-0.6B 전용(다른 모델은 기록 재생, 층 개별 편집 미구현). 모델별 상세 측정 조건·한계(8B 5방법·벤치마크 문항 상한·YOLO/Z-Image fake-quant)는 [`docs/QA.md`](docs/QA.md)와 [`docs/evidence/`](docs/evidence/) 참조.
- **트러블슈팅**: Python 3.11+ 필요 · 포트 충돌 시 `--port 8766` · ③ 레시피 카드 오류 시 `--agent` 플래그 확인.

---

## Target-aware Auto-tune과 압축 배포

임의 혼합 패키지를 풀었다가 표준 W4 로 재양자화하면 품질이 크게 떨어지므로(Qwen3-0.6B PPL `26.46 → 53.30`), 배포 단계에서는 **타깃 런타임의 stock 저비트 커널이 지원하는 포맷만 후보로 배정(Target-aware Auto-tune)**한다.

```bash
# Target-aware GGUF PoC: 실물 후보 오차(상대 SSE) → 정확 배낭(5.75 bpw) → 무손실 조립(SHA 검증)
python -m app.packed_targets --reference deploy/f32.gguf --candidate deploy/q4km.gguf deploy/q8.gguf --out deploy/table.json
python -m app.autotune solve --target llama.cpp-cpu-gguf --table deploy/table.json --budget-bits 23/4 --out deploy/plan
python scripts/quantizer/gguf_apply_plan.py --plan deploy/plan/solution.json --table deploy/table.json --base deploy/q4km.gguf --candidate deploy/q8.gguf --out deploy/mixed.gguf
```

| 배포 경로 | 실행 명령 | 발화 커널 · 실측 (Qwen3-0.6B H100 vLLM 0.21.0 기준) |
|---|---|---|
| **Target-aware GGUF** (혼합) | 위 3단계 (`app.packed_targets` → `solve --target` → `gguf_apply_plan.py`) | **GGML MMQ/MMVQ** · llama.cpp `MUL_MAT` (196/196층). 5.75 bpw `473.9 MB` · `83.0 ms` · PPL `28.25` (원본 BF16 `1,202.6 MB` · `100.4 ms` · `20.95`; 직접 Q8_0 `643.9 MB` · `81.4 ms` · `20.91`) |
| **표준 W4 서빙** (vLLM / CPU) | `scripts/quantizer/hf_packed_export.py` (GPU) · `hf_packed_gguf.py` (CPU Q4_0) | **Machete** (H100) · **Marlin** (A100), `548.9 MB` · PPL `29.79` (Llama-3.2-1B `1,044.0 MB` · `12.70`). 기본 Transformers 로더는 생성 시 BF16 밀집화 |
| **원형 혼합 코드 유지** | `python -m tricast.pack run --package "$PACK" --device cuda --mode tiled --tile-rows 256` | 행 타일 복원 + FP32 Linear(전용 커널 아님). PPL `26.4436`, CUDA 가중치 할당 **−76.3%** (피크 −56.3%) |
| **실제 비트폭 ONNX · 검출기** | `tricast export-onnx --package pkg --out deploy/model.onnx` · `scripts/quantizer/yolo_tune.py onnx` | Qwen3 196/196층 복원 일치(`--kernel matmul_nbits` 선택, [기록](docs/evidence/2026-11-26_onnx_export.md)). YOLO11n `auto_b500`(31%) ORT · OpenVINO · TRT mAP `31.07` 일치 |

<details>
<summary>GPU 전체 파이프라인 · 모델 패키지 빌드 · Claude Code 연동 명령 보기</summary>

```bash
# Auto-tune 전체 파이프라인 (GPU: KL 표 → 배낭 → 프로파일 → 원장 → AI 라운드 → 번들)
python -m app.autotune table --model Qwen/Qwen3-0.6B --revision <sha> --device cuda --split validation --calibrate --out t/table.json
python -m app.autotune solve --table t/table.json --budget-bits 403/128 --out t/auto
python -m app.ledger ingest t --ledger runs/ledger.jsonl
python -m app.tune_loop run --config loop.json --rounds 2 --per-round 4 --proposer claude-code

# 언어 모델 저비트 패키지 생성 · 생성 테스트
python -m tricast.pack build --model Qwen/Qwen3-0.6B --revision <sha> --recipe recipe.yaml --out pkg --ppl
python examples/generate_packed.py deploy/w4 --prompt "What is 2+2?"    # vLLM CUDA W4 생성

# YOLO11n E2E (CPU → ONNX / OpenVINO / TensorRT)
python scripts/quantizer/yolo_tune.py table --work W && python scripts/quantizer/yolo_tune.py solve --work W
python scripts/quantizer/yolo_tune.py onnx --work W3 --setups auto_b500 --int3 int4 --more W
python scripts/quantizer/openvino_export.py --task detector --onnx W3/onnx_int3in4/auto_b500.onnx --gather-split-conv-inputs --image a.jpg --out deploy/openvino
python scripts/quantizer/tensorrt_export.py --model yolo --onnx W3/onnx_int3in4/auto_b500.onnx --image-npy a.npy --out-dir deploy/tensorrt
```

- **Claude Code 연동**: 저장소 루트에서 `claude` 실행 시 [`CLAUDE.md`](CLAUDE.md) → [`AGENTS.md`](AGENTS.md)(절대 규칙·용어집·보호 파일 훅)를 자동 로드한다. `/check`, `/golden` 슬래시 명령 지원.
- **런타임 호환 · 실측 상세**: [압축 추론 근거](docs/evidence/2026-11-26_packed_inference.md) · [런타임 호환](docs/evidence/2026-11-26_runtime_interop.md) · [ONNX 내보내기](docs/evidence/2026-11-26_onnx_export.md) · [YOLO 스윕](docs/evidence/2026-11-26_yolo_size_sweep.md).

</details>

### 검사

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 make check                    # ruff + CPU 테스트
make test-app                                                     # 웹 앱 · Auto-tune · 튜닝 루프 테스트
node scripts/quantizer/autotune_check.mjs out python <table.json> # 브라우저 배낭 = Python 배낭
python evals/run_tune_evals.py --table evals/fixtures/tune_inputs/table.json \
    --ledger evals/fixtures/tune_inputs/ledger.jsonl --fixture s3150=evals/fixtures/tune_inputs/s3150 \
    --mode stored --from-run 2026-11-09T0054 --only r_c1,r_i1 --change re-grade --golden n/a --out /tmp/tricast_evals
```

## 저장소 표준 구조와 이 저장소의 파일

강의 작성지침의 「저장소 표준 구조」와 이름이 다른 파일의 정확한 위치다(평가 대상: 기본 브랜치 `quantizer_develop`, **굵게** 표시가 현재 제품 산출물).

| 표준 위치 | 이 저장소 | 비고 |
|---|---|---|
| `README.md` 실행 방법 | [설치와 빠른 시작](#설치와-빠른-시작) · [MVP 사용자 가이드](#mvp-사용자-가이드) · [핵심 시나리오](#핵심-시나리오--입력--기대-결과--관련-ac-테스트용) | 환경 · 설치 · 명령 · 입력 · 기대 결과 · AC |
| `docs/SPEC.md` (MVP 표시) | [`docs/SPEC.md`](docs/SPEC.md) §6 MVP 열 | ● 31개 (AC1–11 · AC13–32, AC12 제외) |
| `docs/ARCHITECTURE.md` | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 4층 구조 · 불변식 · §8 위협 목록 |
| `src/<패키지>/` | [`src/tricast/`](src/tricast/) · [`app/`](app/) | 양자화/에뮬레이션 엔진 · 웹/Auto-tune |
| `data/seed/` | [`app/web/demo/`](app/web/demo/) · [`evals/fixtures/`](evals/fixtures/) · [`tests/data/`](tests/data/) | 시연 기록 · 평가 입력 · 골든 벡터 ([추가 안내](#추가-안내)) |
| `tests/harness/golden_*.yaml` | [`golden_cases.yaml`](tests/harness/golden_cases.yaml) · [`golden_compare.yaml`](tests/harness/golden_compare.yaml) · **[`golden_tune.yaml`](tests/harness/golden_tune.yaml)** | AC1–6 · AC13–14 · AC24/28 |
| `tests/test_*_golden.py` | [`test_golden.py`](tests/test_golden.py) · [`test_compare_golden.py`](tests/test_compare_golden.py) · **[`test_tune_golden.py`](tests/test_tune_golden.py)** | CPU 111 passed · GPU 전용 1 skip |
| `docs/prompts/delegation_*.md` | [`delegation_golden_harness.md`](docs/prompts/delegation_golden_harness.md) · [`delegation_compare.md`](docs/prompts/delegation_compare.md) · **[`delegation_tune.md`](docs/prompts/delegation_tune.md)** · [`delegation_evals.md`](docs/prompts/delegation_evals.md) | 결함 주입 · 오답 주입 검증 표 |
| `AGENTS.md` · 하니스 | [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · `.claude/` | `/check` · `/golden` · 보호 파일 훅 |
| `evals/` | **[`EVAL_DESIGN.md`](evals/EVAL_DESIGN.md)** · **[`tune_evalset.jsonl`](evals/tune_evalset.jsonl)**(36건) · **[`tune_judge_prompt.md`](evals/tune_judge_prompt.md)** · **[`run_tune_evals.py`](evals/run_tune_evals.py)** · [`results/history.csv`](evals/results/history.csv) · [`judge_labels.jsonl`](evals/judge_labels.jsonl) | v1(`evalset.jsonl`)과 구분. judge 일치율 `0.766` → A8·B8 보류 |
| `logs/trace.jsonl` | [`logs/trace.jsonl`](logs/trace.jsonl) | 운영 추적(요청 ID · 단계 · 결과 · 지연 · 오류) |

## 문서 지도

| 무엇 | 경로 |
|---|---|
| 왜 만드는가 — 문제 정의서 | [`docs/PROBLEM.md`](docs/PROBLEM.md) |
| 무엇을 만드는가 — 제품 스펙과 수용 기준 (AC1–AC32) | [`docs/SPEC.md`](docs/SPEC.md) |
| 기술 타당성 스파이크 — 비트 정확 에뮬레이션과 속도 · 레이어 국소 지표 · Auto-tune | [`cuda_core_bit_exact_emulation.md`](docs/spikes/cuda_core_bit_exact_emulation.md) · [`2026-10-13_layer_sqnr_proxy.md`](docs/spikes/2026-10-13_layer_sqnr_proxy.md) · [`2026-10-13_autotune_mckp.md`](docs/spikes/2026-10-13_autotune_mckp.md) |
| Quantizer 측정 기록 (실행 · 해시) | [`docs/evidence/2026-10-13_quantizer_runs.md`](docs/evidence/2026-10-13_quantizer_runs.md) |
| 같은 크기 여러 벤치마크 · 모델 패키지 · 이미지 생성 기록 | [`docs/evidence/2026-11-12_tune_benchmarks.md`](docs/evidence/2026-11-12_tune_benchmarks.md) · [`docs/evidence/2026-11-13_model_packages.md`](docs/evidence/2026-11-13_model_packages.md) · [`docs/evidence/2026-11-14_zimage_turbo.md`](docs/evidence/2026-11-14_zimage_turbo.md) |
| 압축 추론 · ONNX · 런타임 호환 · YOLO 스윕 기록 | [`docs/evidence/2026-11-26_packed_inference.md`](docs/evidence/2026-11-26_packed_inference.md) · [`docs/evidence/2026-11-26_onnx_export.md`](docs/evidence/2026-11-26_onnx_export.md) · [`docs/evidence/2026-11-26_runtime_interop.md`](docs/evidence/2026-11-26_runtime_interop.md) · [`docs/evidence/2026-11-26_yolo_size_sweep.md`](docs/evidence/2026-11-26_yolo_size_sweep.md) |
| 인터뷰 · 관찰 · Job Story | [`docs/research/interviews.md`](docs/research/interviews.md) |
| 도메인 온톨로지 (정본 YAML / 분석) | [`docs/ontology.yaml`](docs/ontology.yaml) · [`docs/ontology.md`](docs/ontology.md) |
| 코딩 에이전트 규칙 · 용어집 | [`AGENTS.md`](AGENTS.md) (Claude Code 는 [`CLAUDE.md`](CLAUDE.md) 가 import) |
| 구조화 출력 스키마 · 파싱 프롬프트 | [`src/tricast/schemas/`](src/tricast/schemas/) · [`src/tricast/prompts/parse_query.md`](src/tricast/prompts/parse_query.md) |
| 골든 케이스 · 골든 테스트 | [`tests/harness/golden_cases.yaml`](tests/harness/golden_cases.yaml) · [`tests/test_golden.py`](tests/test_golden.py) · [`tests/harness/golden_compare.yaml`](tests/harness/golden_compare.yaml) · [`tests/test_compare_golden.py`](tests/test_compare_golden.py) · [`tests/harness/golden_tune.yaml`](tests/harness/golden_tune.yaml) · [`tests/test_tune_golden.py`](tests/test_tune_golden.py) |
| 위임 프롬프트 원본 · 검증 루프 기록 | [`docs/prompts/delegation_compare.md`](docs/prompts/delegation_compare.md) · [`docs/prompts/delegation_examples.md`](docs/prompts/delegation_examples.md) · [`docs/prompts/wave1/`](docs/prompts/wave1/) · [`docs/prompts/delegation_pack.md`](docs/prompts/delegation_pack.md) · [`docs/prompts/delegation_zimage.md`](docs/prompts/delegation_zimage.md) |
| 골든 하니스 결함 주입 검사 · 용어집 작동 확인 | [`docs/prompts/delegation_golden_harness.md`](docs/prompts/delegation_golden_harness.md) · [`docs/prompts/delegation_tune.md`](docs/prompts/delegation_tune.md) · [`docs/prompts/glossary_check.md`](docs/prompts/glossary_check.md) |
| RAG 설정 · evals 안내 | [`config/rag.yaml`](config/rag.yaml) · [`evals/README.md`](evals/README.md) |
| 웹 앱 (TriCast Studio · Quantizer · 레이어 지도 · Auto-tune) | [`app/README.md`](app/README.md) · [`app/web/autotune.html`](app/web/autotune.html) |
| 아키텍처 — 모듈 경계 · 데이터 흐름 · 불변식 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 시연 시나리오 · QA 기록 | [`docs/DEMO.md`](docs/DEMO.md) · [`docs/QA.md`](docs/QA.md) |
| 튜닝 evals — 지표 · 데이터셋 · judge · 러너 위임 | [`evals/EVAL_DESIGN.md`](evals/EVAL_DESIGN.md) · [`evals/tune_evalset.jsonl`](evals/tune_evalset.jsonl) · [`evals/tune_judge_prompt.md`](evals/tune_judge_prompt.md) · [`docs/prompts/delegation_evals.md`](docs/prompts/delegation_evals.md) |
| 구현 · 검증 상태의 원천 | [`support_matrix.yaml`](support_matrix.yaml) |

## 검증 상태 (`support_matrix.yaml` 기록)

- 독립 구현 대조: NADPE MMA-Emu CUDA 골든 벡터 **1,716건 전부 비트 일치** (FP8 1,200 · NVFP4 172 · MXFP4 344; A100 · V100)
- Triton 커널 = 정확 레퍼런스 (fp64 · int64 · Fraction) 비트 일치 — GPU 스위트 896 passed (H200)
- 실제 칩 대조: H200 WGMMA **141건 중 140건 일치**, 1건(FP32-C 직접 입력) 불일치 — native 비트 일치는 미검증
- 프리셋 8종 모두 출처(`provenance`) 보유. 실제 칩 확인은 Hopper 일부뿐이며 나머지는 출처 기반
- 전체 재실행 (2026-10-09, geneva A100): lint 통과 · CPU 2,274 passed (2 skipped) · GPU 스위트 + 골든 945 passed (1 skipped) · 앱 161 passed — [실행 기록](docs/evidence/2026-10-09_full_check.md)
- 슬라이드 6 의 코드 줄 수: Tri-Cast 레시피 `fp8_f7_lowacc.yaml` 18줄 vs NADPE 공개 FP8 경로 1,316줄 ([`scripts/bench/count_code_lines.py`](scripts/bench/count_code_lines.py), 감소율 98.6%). 슬라이드 4 의 "로그 9·10" 은 현재 [인터뷰 기록](docs/research/interviews.md)의 로그 01·02.

## 참고 자료

누산 모델과 하드웨어 프리셋은 NADPE 논문의 정의와 값을 따른다 — J. Kim, C. Kim, J. Park, "Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps", MICRO'26, artifact [doi:10.5281/zenodo.21505180](https://doi.org/10.5281/zenodo.21505180). 수 형식(OCP MX v1.0, FP8, NVFP4), 양자화 방식(GPTQ, AWQ, SmoothQuant, QuaRot, KIVI), 평가 도구·데이터·모델의 1차 자료는 [`docs/SPEC.md` 참고 자료](docs/SPEC.md#참고-자료)에 있다.

## 라이선스

[MIT](LICENSE). 모델 가중치와 데이터셋은 각 배포처의 라이선스를 따른다 (Llama 3.2 Community License 등).
