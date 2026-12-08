# TriCast

> **모델의 층별 비트폭을 자동 배분하고, 칩 산술을 비트 단위로 검증한 뒤, 실제 압축된 형태로 추론 프레임워크에 배포하는 양자화 프레임워크**

<p align="center"><img src="assets/readme/tune-demo.gif" alt="TriCast Auto-tune 6단계 실제 화면 데모" width="100%"></p>
<p align="center"><sub>실제 <code>tune.html</code> 6단계 리허설 화면 — 브라우저 최적 배분 계산 · 서버 설정 파일 생성 및 지문(SHA-256) 대조는 실시간 실행, 품질 수치(PPL)는 A100 측정 기록.</sub></p>

---

## 소프트웨어 구조와 동작 원리

<p align="center"><img src="assets/readme/architecture.png" alt="TriCast 소프트웨어 구조: 층별 민감도 측정 → 비트폭 배분·AI 튜닝 → 레시피·칩 산술 검증 → 가중치 압축 형식(GGUF·Safetensors·ONNX) 및 추론 프레임워크(vLLM·llama.cpp·ONNX Runtime·OpenVINO·TensorRT·PyTorch) 배포" width="100%"></p>

### 알고리즘을 쉽게 풀어서 설명하면

1. **중요도 지표 측정 (`app/autotune.py`, `app/packed_targets.py` → `table.json`)**
   - 층 내부의 단순 오차만 보면 실제 모델 품질 순위를 맞추지 못합니다. 그래서 **모델 탐색**에서는 수백 개 층 중 **딱 한 층만** 2·3·4·8비트 방식(16종)으로 줄였을 때 **모델 전체의 다음 토큰 예측 확률 분포가 원본에서 얼마나 달라지는지**(순수 양자화 변화량)를 중요도 지표로 잽니다.
   - **타깃 프레임워크 배포(GGUF 등)**에서는 이미 압축된 실물 파일과 원본 가중치 사이의 **상대 제곱 오차**와 **실제 점유 바이트**를 층마다 측정합니다.
2. **휴리스틱: 동적 계획법으로 최적 비트폭 배분 (`app/autotune.py` → `grid.json` · `solution.json`)**
   - 층마다 후보별 `(차지하는 비트 수, 중요도 오차)` 표가 만들어지면, **"전체 평균 비트 ≤ 목표 용량"** 조건 아래 **모든 층의 오차 합이 최소**가 되는 조합을 어림짐작 없이 **동적 계획법으로 1초 내 정확히 계산**합니다.
   - 그 결과 출력에 민감한 층은 4·8비트를 넉넉히 받고, 영향이 적은 층은 2·3비트로 줄어듭니다(브라우저와 Python 계산 결과 동일).
3. **분석 JSON → AI 에이전트 분석 · 코드 검증 (`app/tune_loop.py` → `proposal.json`)**
   - `analyze()` 함수가 휴리스틱 배정(`best`), 손실이 가장 크게 몰린 상위 층과 대안(`loss_concentration`), 조정 가능한 옵션 범위(`option_space`), 과거 측정 원장에서 검색한 층별 가중치 분포·이상치 기록(`retrieved`, 모든 수치마다 측정 ID 포함)을 **하나의 분석 JSON**으로 묶어 격리된 AI 에이전트에 넘깁니다.
   - 에이전트는 이 JSON을 분석해 *"어느 층에 손실과 이상치가 집중되었는지"* **실제 측정 ID를 인용**하며 세부 옵션(가중치 중요도 정렬, 보정 감쇠 값 등) 수정안을 구조화 JSON으로 제안합니다.
   - 제안은 GPU 실행 전 **코드 검증 게이트**를 거쳐 용량 초과 · 존재하지 않는 ID 인용 · 수치 불일치가 있으면 즉시 탈락하고, 통과한 제안만 GPU에서 실측해 더 나아진 결과만 채택합니다.
4. **실제 추론 프레임워크 연결 및 실행 (`src/tricast/`, `scripts/quantizer/`)**
   - 채택된 JSON은 바이트 동일한 설정 파일(`recipe.yaml`, 지문 SHA-256)로 고정되며, 칩별 반올림·덧셈 규칙까지 Triton 커널로 비트 단위 검증합니다(독립 기준 데이터 1,716건 100% 일치).
   - **프레임워크 직결 배포**: 이미 압축된 모델을 풀었다가 재양자화하면 품질이 무너지므로(Qwen3-0.6B PPL `26.46 → 53.30`), **배포 프레임워크의 저비트 전용 커널이 실행할 수 있는 형식들만 1단계 후보 표에 넣어** `solution.json`을 만들고 `gguf_apply_plan.py` · `hf_packed_export.py` · `tricast export-onnx`로 무손실 조립한 뒤 **vLLM · llama.cpp · ONNX Runtime · OpenVINO · TensorRT**에서 바로 실행합니다.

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
