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

<p align="center"><img src="assets/readme/tune-demo.gif" alt="TriCast Auto-tune 6단계 실제 화면 데모: 모델 불러오기 → 크기 20% AI 추천(PPL 26.51) → 직접 편집 → 평가 비교 → 추천 복원 → 결과물 내보내기" width="100%"></p>
<p align="center"><sub>실제 <code>tune.html</code> 6단계 리허설 화면 (브라우저 정확 배낭 계산 · 서버 레시피 YAML 생성 및 SHA-256 대조 실시간 실행, PPL은 A100 사전 측정 기록).</sub></p>

**v2.0 — Quantizer.** 레이어마다 양자화 방법(GPTQ · AWQ · SmoothQuant · MXFP4/8 · NVFP4 · NVINT4 · INT8 · BFP)을
웹 격자에서 클릭하거나 YAML 로 적으면, TriCast 가 레시피 한 장으로 모델에 적용하고 레이어별 오차(MSE · SQNR · 코사인)와
모델 품질(PPL · lm-eval 과제별)을 실행 환경 기록(git SHA · 모델 revision · 레시피 해시)과 함께 돌려준다.

**Auto-tune — 휴리스틱과 AI 를 함께 쓴다.** 크기 예산(가중치 평균 비트)을 주면 ① 층 하나만 양자화한 KL 표 위에서 정확
배낭(휴리스틱)이 층마다 방법을 즉시 고르고, ② Claude 에이전트가 ledger 에서 RAG 로 불러온 레이어 카드(방법별 KL · 레이어
오차 · 가중치/활성 분포 · 희소화 민감도, 숫자마다 레코드 id)를 인용해 그 배정을 고칠 제안을 내며, ③ 코드 검사(예산 · 인용
실존 · 수치 근거)를 통과한 제안만 GPU 로 측정한다. 요청은 문장으로도 받는다 ("Qwen3-0.6B 를 3.2비트 안에서, 첫 블록은
BF16 으로"). 저비트 방법 16종(GPTQ · RHT+GPTQ · AWQ(+clip) · HQQ 2–4비트 · NF4 · INT8)을 층마다 섞는다.

**Target-aware Auto-tune — 저비트 전용 추론 커널 연동.** 임의 혼합 포맷에 커널을 매번 새로 짜지 않고, 배포 타깃 런타임(llama.cpp · vLLM · ONNX Runtime · OpenVINO · TensorRT)이 **실제로 저비트 커널로 실행하는 후보만** `app.packed_targets` → `app.autotune solve --target`에 넣어 층별 혼합 배정을 구한다 (GGUF 혼합 배정 PoC 및 vLLM Machete · Marlin · GGML MMQ/MMVQ 실측 완료 — 아래 [Target-aware Auto-tune과 압축 추론](#target-aware-auto-tune과-압축-추론)).

칩(NPU·GPU 세대)의 수 형식 · 반올림 · MMA 누산 규칙은 같은 레시피의 선택 축이다 — TriCast 가 그 산술을 GPU 의 CUDA
core 에서 **비트 단위로 똑같이** 에뮬레이트한다. 누산 모델(CoFDA · GDFS)은 NADPE 논문(MICRO'26)의 정의를 따르고,
레퍼런스는 그 독립 구현의 골든 벡터와 대조한다. 위 슬라이드는 v2(Quantizer · Auto-tune) 발표 자료다 (v7 덱, 6장은 Quantizer 화면 녹화).

## 전체 소프트웨어 구조

TriCast 는 **4개 핵심 계층 + Target-aware 배포 경로 + LLMOps/보안 검증 루프**로 나뉜다. 어느 진입점(웹 · CLI · Python · 자연어)에서 시작해도 결과물은 SHA-256 으로 고정된 레시피 또는 검증된 타깃 계획이며, 모든 측정값은 실행 환경(`env`)과 함께 기록된다 (상세 불변식 · 테스트 매핑: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

```mermaid
flowchart TB
    subgraph L1["1. 인터페이스 층 (app/web · app/server.py · src/tricast/cli.py)"]
      UI["웹 UI: tune.html(5단계 통합) · quantizer.html · layers.html"]
      CLI["CLI(tricast) · Python API · Claude Code 연동"]
      SRV["FastAPI 서버 (demo / live · replay) + logs/trace.jsonl 운영 추적"]
    end

    subgraph L2["2. 레시피 · 검증 경계 층 (app/quantizer_recipe.py · src/tricast/recipe.py)"]
      RCP["레시피 YAML 1장 (브라우저 JS ↔ Python 바이트 동일) · SHA-256"]
      CHK["AC24/AC28 코드 검사 · JSON 스키마 · 위협 방어(T1–T4)"]
    end

    subgraph L3["3. 양자화 · 칩 산술 엔진 층 (src/tricast/)"]
      REF["정확 레퍼런스 (reference/: fp64 · int64 · Fraction 정본)"]
      KER["Triton 커널 (kernels/: CoFDA · GDFS 비트 정확 에뮬레이션)"]
      ALG["16종 양자화 · 보정 · 패치(nn/) · 평가(PPL · lm-eval · layer_report)"]
      REF -.->|"비트 단위 일치"| KER
    end

    subgraph L4["4. Auto-tune · 근거 · LLMOps 층 (app/ · evals/)"]
      MCKP["정확 배낭 최적화 (app/autotune.py: MCKP · 브라우저 Worker = Python)"]
      RAG["근거 원장 (app/ledger.py) + BM25 RAG (src/tricast/rag.py)"]
      AGT["격리 Claude 제안자 (app/tune_loop.py: 도구 없음 · 스키마 강제)"]
      EVL["정량 평가 러너 (evals/run_tune_evals.py · 36건 · 기준점/R1 · ASR)"]
      RAG --> AGT --> CHK
    end

    subgraph L5["5. Target-aware 배포 · 저비트 추론 커널 층"]
      TGT["Target-aware Auto-tune (app/packed_targets.py → solve --target)"]
      PKG["실제 저비트 산출물: GGUF · HF CT W4 · ONNX · safetensors(--mode tiled)"]
      RT["저비트 커널 실행: vLLM(Machete·Marlin·MMQ) · llama.cpp(MUL_MAT) · ORT/OpenVINO/TRT"]
      TGT --> PKG --> RT
    end

    UI & CLI --> SRV --> CHK --> RCP
    RCP --> ALG --> RAG
    RAG --> MCKP --> RCP
    CHK --> EVL
    ALG --> TGT
    RCP --> PKG
```

| 계층 | 핵심 모듈 | 역할과 설계 불변식 |
|---|---|---|
| **1. 인터페이스 & 운영 추적** | `app/web/tune.html`, `app/server.py`, `src/tricast/cli.py`, `logs/trace.jsonl` | GPU 없이도 `--demo`로 전체 흐름을 탐색하고, 모든 API 요청을 원문/비밀값 없이 `logs/trace.jsonl`에 기록 |
| **2. 레시피 & 보안 경계** | `app/quantizer_recipe.py` ↔ `app/web/js/quantizer.js`, `src/tricast/recipe.py`, `app/tune_request.py` | 브라우저와 Python이 바이트 동일한 YAML 생성(코드 수정 0회). 자연어 요청·RAG 문서·LLM 응답은 코드 검사(`check`)를 거쳐야만 실행 |
| **3. 엔진 (칩 산술 & 양자화)** | `src/tricast/reference/`, `kernels/`, `weight_quant/`, `nn/`, `eval/` | Triton 커널 = 레퍼런스 = NADPE 골든 벡터(1,716건) 비트 일치. 모든 측정값에 `env`(git SHA · 모델 revision · 데이터 지문 · 레시피 해시) 부착 |
| **4. Auto-tune & LLMOps** | `app/autotune.py`, `app/ledger.py`, `app/tune_agent.py`, `app/tune_loop.py`, `evals/` | 층별 KL 표 기반 정확 DP(MCKP)로 층별 배정 후, RAG 인용 기반 AI가 세부 설정 제안(AC24 통과분만 GPU 측정). 실패 추적 → 평가 편입 → 기준점 3회 → 개선 회차(`history.csv`)로 품질 관리 |
| **5. Target-aware 배포** | `app/packed_targets.py`, `src/tricast/pack.py`, `src/tricast/onnx_export.py`, `scripts/quantizer/{gguf_apply_plan,hf_packed_export,yolo_tune}.py` | 런타임별 지원 저비트 커널 후보만으로 혼합 배정(GGUF PoC)하거나 표준 W4/ONNX/타일 패키지로 내보내 비트 일치·품질 검증 |

## 설치와 빠른 시작

```bash
pip install -c constraints.txt -e ".[eval,dev,app]"   # Linux + CUDA GPU 에서는 ".[triton,eval,dev,app]" — 그 외에는 레퍼런스 백엔드
tricast formats && tricast presets      # 등록된 수 형식 20종 · 하드웨어 프리셋 8종 (출처 포함)
tricast cast --format fp8_e4m3 --rounding rne 464 465     # → 448 448 (포화)
tricast recipe-check hopper_fp8_w8a8                      # 스키마 검증 + 레시피 SHA-256
tricast ppl --model Qwen/Qwen3-0.6B --recipe hopper_fp8_w8a8
python -m app.server --demo             # TriCast Studio — GPU 없이 기록된 실행을 탐색 (fastapi, uvicorn)
                                        #   Quantizer 격자: /quantizer.html · 레이어 지도: /layers.html
python -m app.quantizer_recipe --preset qd_mixed           # 화면과 바이트 동일한 레시피 YAML
python -m app.autotune solve --table table.json --budget-bits 9/2 --name auto_4.50 --out out/   # Auto-tune
pip install -c constraints.txt hqq==0.2.8.post1      # 전체 CPU 테스트의 HQQ 사례용 (어댑터가 이 버전에 고정)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 make check       # ruff + CPU 테스트 (스레드 4: 아래 버전 고정)
```

**버전 고정.** [`constraints.txt`](constraints.txt)는 UCL CPU 전체 테스트를 통과한 버전(torch 2.8.0 · transformers 4.55.2 · lm_eval 0.4.13 · datasets 4.8.5, `Makefile`의 `install-cpu`)을 Python 3.11에서 설치하고 그대로 적은 목록이다. Python 3.11 · 3.12에서 쓴다 (torch 2.8.0은 3.14를 지원하지 않는다). 전체 CPU 테스트의 GPTQ 사례 3건은 보정 행렬 `XᵀX`가 비트 단위로 대칭이어야 하는데, Linux MKL(UCL bath, AVX-512)에서는 스레드 1 · 2 · 4일 때만 대칭이고 3 · 12 · 24에서는 최대 2.4×10⁻¹³ 어긋났다. 그래서 위 명령은 스레드를 4로 준다 (macOS 기본 8스레드에서는 통과). 빈 환경에 이 파일로 설치해 골든 · CPU · 앱 테스트를 확인한 기록은 [docs/evidence/2026-11-27_constraints.md](docs/evidence/2026-11-27_constraints.md)에 있다.

**환경 변수.** 필수는 없다. 선택: `TRICAST_TRACE_PATH`(추적 파일, 기본 `logs/trace.jsonl`) · `TRICAST_AUTOTUNE=0`(Triton 타일 탐색 끔) · `TRICAST_OFFICIAL_DIR`(공식 구현 클론 위치, 기본 `~/.cache/tricast/official`) · `TRICAST_HOOKS=off`(Claude Code 훅 끔). 다른 머신에서 전체 CPU 테스트를 돌릴 때는 `MKL_CBWR=COMPATIBLE` · `PYTHONPATH=src`를 준다. Auto-tune의 실시간 호출은 API 키 대신 로그인된 `claude` CLI를 쓰고, v1 요청 파싱 평가(`evals/run_evals.py --llm anthropic`)만 `ANTHROPIC_API_KEY` · `TRICAST_AGENT_MODEL`을 읽는다.

## 최종 평가 면담: 요청 한 건을 끝까지 확인하기

**처음에는 재생으로 시작한다.** Python 3.11 또는 3.12에서 위 설치를 마치고 저장소 루트에서 실행한다. GPU나 모델 계정은 필요 없다. 기본 주소는 `127.0.0.1:8765`이며, 인증 없는 시연 서버를 외부에 공개하지 않는다.

```bash
python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
  --replay app/web/demo/autotune/replay          # 요청마다 logs/trace.jsonl 에 한 줄 추가
# 다른 터미널
curl -si http://127.0.0.1:8765/api/autotune/parse -H 'Content-Type: application/json' \
  --data-binary '{"text":"레이어별로 알아서 최적화해줘"}'
tail -1 logs/trace.jsonl
```

- **AC28:** 모델·크기를 지정하지 않은 요청이다. 응답은 `mode: replay`, `request.outcome: needs_clarification`이며 두 가지를 되묻는다. 응답의 `X-Request-ID`와 JSONL 행의 `request_id`를 대조한다. 공개 추적에는 원문·헤더 대신 길이·허용된 입력 특성, 처리 단계, 결과, 모델 식별자(재생은 녹화 당시 값, 미확인·호출 전 거절은 null), 버전, 지연, 오류 코드가 남는다. 기록 위치는 기본 [logs/trace.jsonl](logs/trace.jsonl)이고 `--trace-file <경로>` 또는 `TRICAST_TRACE_PATH`로 바꾼다. 연습 실행은 `--trace-file /tmp/…`처럼 저장소 밖에 쓴다.
- **임의 문장 시연:** 재생에 없는 문장은 404 `not_recorded`이다. 임의 문장을 **새로** 해석하려면 전체 설치와 로그인된 `claude` CLI가 있는 기기에서 위 명령의 `--replay app/web/demo/autotune/replay`만 뺀다. `claude auth status`와 사용 한도를 먼저 확인한다. 제공자 한도 초과는 HTTP 503 `provider_limited`이지 AC28의 거절(422)이 아니다. 키·원시 녹화는 제출하지 않는다.
- **실패에서 테스트까지:** [추적](logs/trace.jsonl)의 `q-705d79f930ce489f825e9b610c229788` → [v2 세트](evals/tune_evalset.jsonl)의 `r_c11` → [수정 전 UCL 채점](evals/results/2026-11-26T0757.json). 한글 573자가 NFD에서 1,173자로 세어져 모델 호출 전 422가 났다. 사람이 정한 기대는 **Qwen/Qwen3-0.6B · 평균 4비트 · tune**이다. 수정 전 재채점은 32/36, 고정 보안 사례의 공격 성공은 0/5였다. 같은 커밋 `26fc532`의 live 기준점 3회(`0838`·`0851`·`0915`)에서도 `r_c11`만 코드 검사로 실패했다. 개선 회차 **R1**(`7e00e19`, NFC 정규화)에서 `r_c11`이 통과하고 A1 0.900→1.000, A7 0.967→1.000(변동 폭 0), 공격 성공 0/5를 유지해 팀이 채택했다 ([결과 표](evals/EVAL_DESIGN.md#최종-면담-기준점-3회와-r1-결과-2026-11-26)).
- **보안과 개선 이력:** [위협 4종·검사 코드·사례 5건](docs/ARCHITECTURE.md#8-위협-목록-auto-tune-요청과-제안), [지표와 회차 판정법](evals/EVAL_DESIGN.md#최종-면담-36건의-측정-순서), [회차별 CSV](evals/results/history.csv). judge의 독립 사람 라벨 일치율은 0.766(목표 0.80 미달)이므로 judge 점수로 개선을 주장하지 않는다.

## MVP 사용자 가이드

처음 보는 분이 **GPU · 계정 · API 키 없이 5분 안에** 핵심 기능을 실행해 보는 안내다. 기본 브랜치에서 이 안내대로 실행되며, 실행 방법이 바뀌면 이 절을 고친다.

### 서비스 소개

| | |
|---|---|
| 팀 이름 | **OAB(13팀)** |
| 서비스 이름 | **TriCast** |
| 대상 사용자 | 큰 언어 모델을 작게 줄여(양자화) 칩이나 서버에 올려야 하는 엔지니어 |

- **해결하려는 문제**: 모델을 줄이려면 층마다 어떤 방법으로 줄일지 정해야 한다. 예시 모델(Qwen3-0.6B)만 해도 층 196개 × 방법 16종이라 손으로는 다 볼 수 없고, 조합을 바꿀 때마다 코드를 다시 짜고 모델 전체를 다시 평가해야 해서 배정을 정하는 데 3주~3개월이 걸린다 ([문제 정의](docs/PROBLEM.md)).
- **이번 MVP 에서 쓸 수 있는 핵심 기능** — 화면 하나에서 순서대로:
  1. **모델** 넣기
  2. **Auto-tune (AI 추천)**: 목표 크기만 고르면 층마다 방법을 골라 주고, AI 가 GPU 로 재서 찾은 세부 설정을 더한다
  3. **직접 편집**: 추천을 사람이 바꿔 본다
  4. **평가**: 그 셋업의 품질을 원본 · 다른 방법과 비교한다
  5. **결과물**: 최종 모델의 압축 크기(원본 대비, 계산값), 레시피 묶음(zip) 내보내기, 그리고 실제로 만든 저비트 모델 파일 — 언어 모델은 정수 코드를 담은 safetensors 패키지, YOLO11n 은 INT4 · INT8 가중치 ONNX 파일
  6. **다른 모델**: Qwen3-8B (언어) · YOLO11n (물체 검출) · Z-Image-Turbo (이미지 생성) 에서 같은 크기의 기존 방법과 우리 방법을 비교 (미리 잰 기록 재생)

### 실행 및 접속 방법

- **저장소**: https://github.com/Youngmin17/TriCast (브랜치 `quantizer_develop` — 기본 브랜치)
- **지원 환경**: macOS · Linux (Windows 는 WSL), Python 3.11 이상 (아래 최소 설치는 3.11 · 3.14 에서 확인), 최신 Chrome · Edge · Safari. **GPU 는 필요 없다.** (확인한 환경: macOS + Chrome)

```bash
git clone https://github.com/Youngmin17/TriCast.git && cd TriCast
python3 --version                                            # 3.11 이상이어야 한다 (macOS 기본 python3 는 3.9)
python3 -m venv .venv && source .venv/bin/activate
pip install -c constraints.txt fastapi uvicorn pillow numpy jsonschema pyyaml   # 이 체험에 필요한 것만 (torch 불필요)
PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
  --replay app/web/demo/autotune/replay
```

서버가 뜨면 브라우저에서 **http://127.0.0.1:8765/tune.html** 을 연다 (`file://` 로 직접 열면 동작하지 않는다). 끌 때는 터미널에서 Ctrl+C.

### 핵심 기능 체험 순서

**역할**: "이 모델을 원본의 20% 크기로 줄여 달라"는 요청을 받은 엔지니어. **목표**: 추천 셋업을 받고, 직접 바꿔 보고, 품질 차이를 숫자로 확인한다.

| 단계 | AC | 누를 것 | 보이는 것 |
|---|:-:|---|---|
| ① 모델 | AC22 | **불러오기** (모델 칸은 `Qwen/Qwen3-0.6B`) | Linear 196개 · 방법 16종. ② 에 목표 크기 버튼 6개가 열린다 |
| ② Auto-tune | AC22 · AC24 · AC27 | 목표 크기 **20%** | "AI 추천 PPL 26.51" 과 이유 두 줄: 층마다 방법을 다르게 골라 33.31 → 27.04, AI 가 찾은 세부 설정을 더해 27.04 → 26.51 |
| ③ 직접 편집 | AC15 · AC16 | **층별 배정** 목록에서 `AWQ+클립 3비트` | 격자 196칸이 한 색(3비트)으로 바뀌고, 레시피 파일이 `u_awq_clip_int3.yaml` 로 바뀐다. 머리에 "직접 편집함" |
| ④ 평가 | AC17 · AC3 | **평가 결과 불러오기** | PPL **33.31** 과 비교 막대. "Auto-tune 추천(PPL 26.51)은 이 편집보다 … 55% 작습니다" |
| 되돌리기 | AC17 · AC22 | ③ 의 **추천으로 되돌리기** → ④ **평가 결과 불러오기** | PPL **26.51**. 막대: 한 방법 최선 33.31 · Auto-tune 배정 27.04 · AI 세부 설정 26.82 / 26.51 |
| 여러 벤치마크 | AC29 · AC18 | ④ 아래 **같은 크기, 여러 벤치마크** 표 | PPL 2개(WikiText-2 · C4)와 정확도 7과제(LAMBADA · ARC-E · ARC-C · HellaSwag · PIQA · WinoGrande · MMLU)마다 원본 / 기존 방법(그 과제에서 이 크기 안 한 방법 최선) / 우리 방법과 차이 ± 표준오차. 20% 에서는 PPL 이 34.06 → 27.12 로 낮지만 정확도는 우리 우세 0 · 차이 없음 6 · 기존 우세 1 (MMLU). ② 에서 **19%** 를 고르면 맞는 한 방법이 2비트(13%)뿐이라 기존이 무너진다: LAMBADA 0.0 → 15.7, 정확도 평균 30.2 → 36.6 (+6.3 ± 0.7) |
| ⑤ 결과물 | AC30 | 평가가 나오면 열린다. **레시피 묶음 받기 (.zip)** | 압축 크기 막대: 파일 전체 1.50 GB → 0.80 GB (53%, Linear 가중치만 20% 로 줄고 임베딩 · 출력층은 그대로). `act_damp05_r3_tricast.zip` 이 받아진다. 아래 **모델 패키지**: 이 레시피로 실제로 만든 파일 0.51 GB (출력층이 임베딩과 묶여 한 번만 저장돼 계산값보다 작다) · 196층 모두 TriCast 가 곱하는 가중치와 비트 단위로 같음 · PPL TriCast 26.446 / 패키지 26.441 (−0.02%) · 코드만 GPU 에 올리면 0.49 GB |

### 다른 모델 — 같은 크기에서 기존 방법과 우리 방법 (기록 재생)

AC 는 [`docs/SPEC.md`](docs/SPEC.md#6-수용-기준) §6 의 수용 기준 번호다. ① 의 모델 목록에서 고른다. **기존 방법** = 모든 층에 한 방법(또는 흔히 쓰는 규칙), **우리 방법** = Auto-tune 이 같은 크기 안에서 층마다 고른 배정이다. 아래 모델은 미리 잰 기록을 재생한다 — GPU 평가 버튼 · AI 세부 설정 · 직접 편집 57개는 Qwen3-0.6B 에만 있다.

| 모델 | AC | 누를 것 | 보이는 것 |
|---|:-:|---|---|
| Qwen3-8B · 언어 모델 | AC29 · AC30 | 목록에서 `Qwen3-8B · 언어 모델` → **불러오기** → ② 크기 **19%** (또는 **18%**) → ④ **평가 결과 불러오기** | 19% 의 ⑤ 에 모델 패키지 5.11 GB (원본 16.38 GB) — 252층 비트 일치, 빌드할 때 잰 TriCast PPL 이 ④ 의 기록과 비트 단위로 같고 패키지 PPL 은 +0.03%. **기존 방법이 무너지고 우리 방법은 남는 크기만** 고를 수 있게 했다 (`models.json` 의 `sizes`). 한 방법은 2 · 3 · 4비트 계단뿐이라 18% · 19% 안에 맞는 것은 GPTQ 2비트(13%)이고 PPL 915 다. Auto-tune 은 19% PPL 11.22 · 18% PPL 11.94 (원본 9.72; 20% 의 GPTQ 3비트는 11.15). 아래 여러 벤치마크 표: 19% 정확도 평균 28.8 → 61.8 (+33.0 ± 0.7), 18% 28.8 → 56.3 (+27.5 ± 0.7), 7과제 모두 우리 우세. 언어 모델은 생성한 답을 화면에 보이지 않는다 (숫자만). 다른 크기(16% · 17% · 20% · 26%)의 측정은 데이터와 근거 문서에 그대로 있다 |
| YOLO11n · 물체 검출 | AC31 | 목록에서 `YOLO11n · 물체 검출` → **불러오기** → ② 크기 **26%** → ④ **평가 결과 불러오기** | Conv 87층 줄과 COCO mAP50-95 막대: 원본 39.5 · INT8 가장자리 + INT4 (흔한 규칙) 1.4 · INT4 균일 1.1 · **Auto-tune 24.4**. 그 아래 **COCO 세부 지표** 표 — 같은 평가를 IoU 기준(AP50 · AP75)과 물체 크기(작은 · 중간 · 큰)로 나눠 원본 / 기존 방법(지표마다 이 크기 안 최선) / 우리 방법: 26% 에서 AP75 1.3 → 26.4, 작은 물체 0.9 → 11.6 (원본 42.8 · 20.0). 아래에 같은 사진 3장의 검출 상자 — 원본 / 기존 방법 / 우리 방법 ("원본 상자 12/19 유지" 처럼 원본이 찾은 물체를 몇 개 다시 찾았는지). 크기 25% 에서는 INT4 균일 1.1 · Auto-tune 23.8. ⑤ 에서 셋업마다 **ONNX 파일을 내려받는다** — 가중치가 INT4 · INT8 정수로 들어 있고 onnxruntime 으로 바로 돈다 (26% Auto-tune 1.66 MB, onnxruntime 으로 잰 mAP 가 PyTorch 기록과 10⁻⁷ 안에서 같다) |
| Z-Image-Turbo · 이미지 생성 | AC32 | 목록에서 `Z-Image-Turbo · 이미지 생성` → **불러오기** → ② 크기 **19%** → ④ **평가 결과 불러오기** → 이미지 탭 | Linear 275층 줄과 원본 이미지와의 SSIM 막대 (× 100, 100 = 원본과 같은 이미지): 19% 에서 기존 최선은 INT2 균일(13%) 19.4 — 이미지가 잡음이 된다 — · **Auto-tune 57.5** (INT3 균일 19.7% 의 58.8 에 가깝다). 그 아래 SSIM · PSNR 표, 판정 줄, 같은 프롬프트 · 같은 초기 잡음으로 만든 이미지 3장 (원본 / 기존 방법 / 우리 방법, 원본 대비 PSNR). 크기 버튼은 5개: **19% · 16%** 는 첫 결과를 본 뒤 더한 계단 사이 크기 (판정 규칙은 재기 전에 정함, 짝 INT2 균일 — 둘 다 24개 프롬프트 모두에서 원본에 더 가까움, **우리 우세**), **20% · 26% · 27%** 는 측정 전에 정한 짝과의 판정 (크기 3개 Holm): 20% INT3 균일 58.8 → 61.4 **우리 우세** (18/24, p 0.026) · 27% 흔한 규칙 67.9 → 70.7 **우리 우세** (17/24, 0.049) · 26% INT4 균일 67.1 → 69.7 **차이 없음** (17/24, 0.060) — 같은 비트 수에서는 차이가 작다. 이미지 3장은 측정 전에 정한 평가 프롬프트 앞 3개라, 26% 의 첫 장처럼 우리 방법이 더 먼 것도 그대로 나온다. ⑤ 는 크기 계산만 있고 모델 패키지는 만들지 않았다 |

### 기대 결과 및 확인 방법

- **정상 실행**: ④ 에 큰 숫자(PPL)와 막대가 나오고, 제목 줄에 "기록된 GPU 측정 · A100 …" 과 "레시피 파일 SHA 일치" 칩이 붙는다. ③ 의 레시피 파일 카드에는 "✓ GPU 가 측정한 바로 그 파일" 이 보인다.
- **결과물**: ⑤ 의 **레시피 묶음 받기** 로 받는 zip — 레시피 파일(YAML, GPU 가 측정한 바로 그 파일), `evaluation.json`(측정 기록), `size.json`(압축 크기 계산), 적용 명령이 든 `README.md`. 레시피 파일 하나로 같은 셋업을 다시 적용한다 (코드 수정 없음). zip 에는 모델 가중치를 넣지 않는다. 저비트 모델 파일은 ⑤ 의 **모델 패키지** 에 따로 나온다 — 언어 모델 패키지(수백 MB ~ 수 GB)는 GPU 클러스터에 있고 화면에는 파일 목록 · 크기 · 검사 결과와 만드는 명령이, YOLO11n 의 ONNX 파일(1.5 MB 안팎)은 바로 내려받기가 있다.
- **다른 입력으로 다시**: ② 에서 다른 목표 크기(16% · 19% · 22% · 26% · 27%)를 고르거나, ③ 에서 다른 "한 방법" · 다른 세부 설정을 고른 뒤 ④ 를 다시 누른다. 고를 때마다 평가는 지워지고 새로 불러온다. 주소창의 주소를 복사해 두면 같은 셋업으로 다시 열린다.
- **자동 확인 (선택, Node 22 이상 + Chrome)**: `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `REHEARSAL_DONE 6/6` 가 나오면 위 순서가 그대로 동작한 것이다.

### 핵심 시나리오 — 입력 · 기대 결과 · 관련 AC (테스트용)

화면 체험(위)과 같은 기능을 입력 하나 · 기대 결과 하나로 확인한다. AC 는 [`docs/SPEC.md`](docs/SPEC.md#6-수용-기준) §6 의
번호이고 (MVP 범위 = MVP 열에 ● 인 31개, AC12 제외), 골든 케이스 이름은 `tests/harness/` 의 `id` 다.
명령은 저장소 루트에서 `pip install -e ".[eval,dev,app]"` 뒤에 실행한다 (화면 확인은 Node 22 이상 + Chrome).

| # | 시나리오 | 입력 예 | 기대 결과 | AC | 확인 명령 |
|:-:|---|---|---|:-:|---|
| 1 | 같은 크기에서 층별 추천 받기 (화면) | 모델 `Qwen/Qwen3-0.6B`, 목표 크기 20% | AI 추천 PPL 26.51 (한 방법 최선 33.31 · Auto-tune 배정 27.04), 레시피 파일이 측정한 파일과 SHA-256 일치 | AC22 · AC24 · AC27 | 위 데모 서버를 띄운 뒤 `node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal` → `REHEARSAL_DONE 6/6` |
| 2 | 예산이 어떤 배정보다도 작은 튜닝 요청 | 해석 결과 `{"model": "Qwen/Qwen3-0.6B", "budget_bits": "1.5"}` | 배정하지 않고 `conflict` — "cheapest assignment these constraints allow is 2.1406 bits" (코드가 표에서 계산) | AC28 | `pytest tests/test_tune_golden.py -k budget_below_any_assignment` |
| 3 | 모델이 빠진 튜닝 요청 | 해석 결과 `{"budget_bits": "3"}` (모델 없음) | 모델을 지어내지 않고 `needs_clarification` + 질문 | AC28 | `pytest tests/test_tune_golden.py -k no_model_asks` |
| 4 | ledger 에 없는 근거를 인용한 AI 제안 | 데모 세션 제안의 인용에 `E000000000000` 추가 | 거부 — "cited ids not in the ledger", 세션에 제안이 기록되지 않음 | AC24 | `pytest tests/test_tune_golden.py -k cite_outside_ledger` |
| 5 | 칩의 수 형식으로 값 변환 | `tricast cast --format fp8_e4m3 --rounding rne 464 465` | `448.0 448.0` (FP8 E4M3 최댓값으로 포화) | AC1 | 명령 그대로 · 골든 `cast_fp8_rne_saturating_boundary` |
| 6 | 잘못된 레시피 | `group_size: -1` 인 레시피 YAML → `tricast recipe-check bad.yaml` | 모델을 건드리기 전에 거부 — `defaults.weight.group_size: -1 is less than the minimum of 0` (종료 코드 2) | AC5 | 명령 그대로 · 골든 `recipe_error_negative_group_size` |
| 7 | 조건이 다른 두 평가 기록의 PPL 비교 | 데이터셋 지문이 `fp` 와 `other` 인 두 기록 | 비교하지 않고 거부 — 오류 경로 `metrics.ppl.dataset_fingerprint` | AC14 | `pytest tests/test_compare_golden.py -k dataset_mismatch` |
| 8 | 튜닝 evals 재채점 (LLM 호출 없음) | 저장된 기준선 응답 `2026-11-09T0054` (35 케이스) | 코드 층 A1–A7 목표 충족, 절대 규칙(A2 · A6 · B2 · B3 · B5) 0건 | AC28 · AC24 | 아래 [검사](#검사) 절의 `python evals/run_tune_evals.py … --mode stored` |

골든 케이스 전체: `pytest tests/test_golden.py tests/test_compare_golden.py tests/test_tune_golden.py -q -rs` (CPU 에서는 GPU 전용
`e2e_bf16_passthrough_ppl` 1건만 skip 이 정상).

### 추가 안내

- **계정 · 접근 권한**: 필요 없다. 내 PC 에서만 도는 서버다 (로그인 · API 키 없음).
- **샘플 데이터 · 사전 준비**: 모두 저장소에 들어 있다 — GPU 측정 기록 `app/web/demo/autotune/bundle.json`, AI 튜닝 세션 `evals/fixtures/tune_inputs/s3150/`, 모델 목록 `app/web/demo/autotune/models.json`, Qwen3-8B 기록 `app/web/demo/autotune/qwen3-8b/` (측정 · 벤치마크), 0.6B 벤치마크 `app/web/demo/autotune/benchmarks.json`, YOLO11n 기록 `app/web/demo/autotune/yolo11n.json` (사진은 `app/web/demo/media/`), Z-Image-Turbo 기록 `app/web/demo/autotune/zimage.json` (생성한 이미지는 `app/web/demo/media/zimage/`). 모델 파일을 내려받지 않는다.
- **필요한 배경지식**: 세 가지면 된다. *양자화* = 모델의 숫자를 적은 비트로 저장해 크기를 줄이는 것. *크기 20%* = Linear 층 가중치가 원본(16비트)의 1/5 크기 (임베딩 · 출력층은 그대로라 파일 전체는 ⑤ 에 따로 나온다). *PPL* = 모델이 다음 단어를 얼마나 헷갈리는지 잰 값으로, **낮을수록 좋다** (원본은 20.97).
- **GPU 가 필요한 부분과 체험 방법**: 품질(PPL)을 실제로 재려면 GPU 가 필요하다 (A100 에서 수 분). 이 체험에서는 A100 으로 **미리 재 둔 기록**을 보여 준다 — 화면의 숫자는 지어낸 값이 아니라 측정 기록이고, 레시피 파일이 측정한 파일과 같은지 지문(SHA-256)으로 대조한다. 지금 실제로 도는 것은 층별 배정 계산(브라우저)과 레시피 파일 생성(서버)이다.
- **제한 · 미구현**:
  - GPU 평가 · AI 세부 설정 · 직접 편집 57개는 `Qwen/Qwen3-0.6B` 만이다. 다른 모델은 기록 재생이고 AI 튜닝 세션이 없다 (② 의 이유 줄이 "층별 자동 배정" 하나).
  - Qwen3-8B 의 층별 오차 표는 방법 5가지(BF16 · GPTQ 4 · 3 · 2비트 · INT8)만 쟀다 (0.6B 는 16가지). 그래서 비교 대상인 "한 방법 최선" 도 GPTQ · INT8 가운데 최선이고, 한 방법과 크기가 같은 20% · 26% 에서는 이득이 0.6B 보다 작다 (원본에서 벌어진 정도 −16% · −12%, 0.6B 는 −51% · −48%). 측정 기록의 답은 20% · 26% 크기에서 두 셋업 모두 대체로 맞아 차이가 작다. 큰 차이는 한 방법의 계단 사이 크기(17–19%)에서 나는데, 그 크기의 기존 방법은 한 단계 아래인 13% 크기의 GPTQ 2비트다 — 같은 비트 수의 비교가 아니라 "그 크기 안에서 고를 수 있는 것" 끼리의 비교다. 화면의 8B 크기는 이 조건을 만족하는 18% · 19% 만 보인다 (기존 PPL ≥ 원본의 10배 · 생성한 답이 깨짐, 우리 PPL ≤ 1.3배 · 답이 읽힘 — 답은 측정 기록에만 있고 화면에는 없다). 16% · 17% 는 우리 답도 무너지고, 20% · 26% 는 둘 다 정상이라 뺐다. 2비트 전용 최신 방법(QuIP# · AQLM 같은 벡터 양자화)은 2비트에서도 무너지지 않는다 — 여기 기존 방법은 GPTQ 같은 스칼라 양자화만이다. 언어 모델의 생성한 답은 화면에서 뺐다 — 출력 비교는 YOLO11n 의 검출 상자와 Z-Image-Turbo 의 생성 이미지만 보인다. 측정은 H200 한 장, 보정 WikiText-2 train 128 × 2048 (seed 42), PPL 은 고르는 데 쓰지 않은 test 298,862 토큰, 답은 생각 모드를 끈 greedy (최대 160 토큰).
  - 여러 벤치마크 표 (`scripts/quantizer/tune_bench.py`, 근거 `docs/evidence/2026-11-12_tune_benchmarks.md`): 레시피를 적용한 모델이 느려(8B 는 H200 에서 초당 약 620 토큰) **문항 수를 줄였다** — LAMBADA · ARC-E · HellaSwag · PIQA 는 앞 1,000문항, MMLU 는 0-shot 으로 분야마다 앞 20문항(1,140), ARC-C · WinoGrande 는 전체. 표가 문항 수와 전체 수를 함께 적는다. 기존 방법 칸은 과제마다 결과를 보고 고른 최선이라 기존 쪽에 유리하고, 판정(2 표준오차)은 과제마다 따로라 다중 비교 보정이 없다. 0.6B 표는 H100 에서 다시 재서 위 막대(A100)와 같은 레시피의 PPL 이 최대 2.2% 다르다. PPL 은 문항별 기록이 없어 판정하지 않는다.
  - YOLO11n 은 **가중치만** 양자화한 fake-quant 다 (출력 채널마다 대칭 absmax · FP16 스케일, 활성값 FP32) — 칩 산술이 아니다. 26% 크기의 Auto-tune 도 원본보다 mAP 가 15.0 낮다. mAP 는 CPU 에서 쟀다 (보정 128장과 겹치지 않는 COCO val2017 4,872장).
  - Z-Image-Turbo 도 **가중치만** 양자화한 fake-quant 다 (보정 없는 RTN: INT8 은 출력 행마다, INT4 · 3 · 2 는 입력 128개마다 FP16 스케일 + 영점, 활성값 · 텍스트 인코더 · VAE 는 그대로). V100 에서 FP16 이 값 범위를 넘어 **FP32 · 512 px** (모델 기본 1024 px) 로 쟀다. SSIM · PSNR 은 원본 모델이 같은 시드로 만든 이미지와의 차이이지 이미지 품질(사람 평가 · CLIP 점수)이 아니다. Auto-tune 도 원본에서 SSIM 이 29–63 떨어진다 (27% → 16%) — 8단계 생성에서는 작은 오차도 이미지 구도를 바꾼다 (INT8 균일 50% 도 90.1). 19% · 16% 는 첫 결과를 본 뒤 "기존이 무너지는 크기" 로 더한 시연용 크기다 (8B 의 18% · 19% 와 같은 방식, 같은 비트 수끼리의 비교가 아니다). 16% 의 Auto-tune 은 무엇을 그렸는지 알아볼 수 있지만 잡음이 많다 (SSIM 37.3). 층별 오차 표는 프롬프트 4개로 쟀다. 모델 패키지는 만들지 않았다.
  - 직접 편집은 GPU 로 재 둔 조합만 고를 수 있다 (전체를 한 방법으로 · 세부 설정, 6개 크기에 모두 57개). **층 하나씩 바꾸는 편집은 아직 없다.**
  - GPU 에서 바로 평가하는 버튼은 GPU 서버(`--live`, CUDA)에서만 나온다. 이 경로는 가짜 GPU 로 화면 처리만 확인했다.
  - ⑤ 의 압축 크기는 **계산값**이다 (원본 파일의 텐서 수 × 고른 비트). 실제로 만든 모델 패키지는 두 셋업뿐이다 — 0.6B 20% AI 추천(`act_damp05_r3`)과 8B 19% (`auto_3.00`). 다른 셋업은 ⑤ 에 만드는 명령만 나온다. 이 화면에서 쓰는 종전 패키지 실행기는 정수 코드를 풀어 PyTorch 행렬곱으로 계산하며 저비트 전용 커널을 쓰지 않는다. CLI의 타일 실행과 표준 GGUF·HF 배포는 [별도 실측](docs/evidence/2026-11-26_packed_inference.md)을 참조한다. HQQ 층은 공식 라이브러리가 정수 코드를 남기지 않아 BF16 으로 저장한다 (0.6B 에서 4층). 웹에서 바로 내려받는 ONNX는 YOLO11n이다. 언어 모델의 실제 비트폭 ONNX는 아래 CLI로 별도 생성한다.
  - 글꼴은 인터넷이 있을 때 내려받는다 (없으면 기본 글꼴로 보인다).
- **알려진 오류와 해결**:
  - `python3` 가 3.10 이하 → 3.11 이상을 설치해 `python3.12 -m venv .venv` 처럼 만든다 (`constraints.txt` 의 numpy 2.4.6 은 3.11 이상).
  - ③ 에 "레시피 파일: … --agent …" 가 나옴 → 서버를 위 명령처럼 `--agent …` 를 붙여 다시 띄운다.
  - 포트 8765 를 이미 쓰는 중 → 명령 끝에 `--port 8766` 을 붙이고 주소의 포트도 바꾼다.
- **피드백**: GitHub 이슈로 남겨 주면 된다 (무엇을 하려 했는지 · 본 화면 · 기대한 것).

## Claude Code 로 쓰기 — 이렇게 시키면 된다

이 저장소는 [Claude Code](https://docs.claude.com/claude-code) 가 규칙을 읽고 일하도록 준비돼 있다. 저장소 루트에서 `claude` 를
띄우면 [`CLAUDE.md`](CLAUDE.md) 가 [`AGENTS.md`](AGENTS.md) (절대 규칙 · 용어집 · 자주 쓰는 명령)를 불러온다. 처음 한 번 `/context` 를
쳐서 목록에 `CLAUDE.md` 와 `AGENTS.md` 가 함께 있는지 확인한다.

```bash
cd TriCast && claude        # Claude Code 설치 · 로그인 뒤. 전체 기능은 pip install -e ".[eval,dev,app]" (GPU 노드는 ".[triton,eval,dev,app]")
```

| 하고 싶은 것 | Claude 에게 이렇게 말한다 | Claude 가 돌리는 것 | 확인할 것 |
|---|---|---|---|
| 데모 화면 | "데모 서버 띄우고 튜닝 화면 주소 알려줘" | `PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json` | http://127.0.0.1:8765/tune.html 에서 위 체험 순서가 그대로 된다 |
| 검사 | `/check` | `make lint` → `make test` → 골든 테스트 (파일 수정 없음) | ruff 경고 0, passed · skipped 와 skip 사유 (CPU 에서는 GPU 전용 1건 skip 이 정상) |
| 골든 진단 | `/golden` | 골든 케이스 세 묶음을 `-v -rfs` 로 (수정 없음) | 케이스마다 대응 AC · 통과 여부 · 근거 표 |
| 수 형식 확인 | "FP8 E4M3 에서 464 를 RNE 로 반올림하면?" | `tricast cast --format fp8_e4m3 --rounding rne 464` | 448 (최댓값으로 포화) |
| 레시피 검사 | "hopper_fp8_w8a8 레시피가 맞는지 보고 해시 알려줘" | `tricast recipe-check hopper_fp8_w8a8` | 스키마 통과와 레시피 SHA-256 |
| 층별 레시피 만들기 | "q · k · v 는 INT8, 나머지는 NVFP4 인 레시피 YAML 만들어줘" | 격자 JSON → `python -m app.quantizer_recipe --from-json grid.json` → `tricast recipe-check` | 화면이 만드는 것과 바이트가 같은 YAML 과 그 해시. 요청에 없던 값을 채웠다면 무엇을 채웠는지 함께 알려 준다 |
| 품질 평가 (GPU) | "Qwen3-0.6B 에 hopper_fp8_w8a8 적용해서 WikiText-2 PPL 재줘. 환경 기록까지" | `tricast ppl --model Qwen/Qwen3-0.6B --recipe hopper_fp8_w8a8` | PPL 과 실행 기록 (git SHA · 모델 revision · 데이터 지문 · 레시피 해시) |
| 어느 층이 문제인지 (GPU) | "이 레시피에서 오차가 큰 층부터 보여줘" | `tricast report --model … --recipe …` | 레이어별 MSE · SQNR · 코사인, 모델 logits KL |
| Auto-tune (표는 GPU) | "Qwen3-0.6B 를 평균 403/128 비트 안에서 층마다 골라주고 실제로 재줘" | `python -m app.autotune table …` → `solve --budget-bits 403/128` → `measure` | 층별 배정, 예측과 측정 PPL, 같은 크기 한 방법 최선과의 비교 |
| AI 세부 설정 (Claude 로그인) | "Auto-tune 추천에 AI 라운드 두 번 돌려줘" | `python -m app.tune_loop run --config loop.json --rounds 2 --per-round 4 --proposer claude-code` | 제안마다 인용한 레코드 id, 코드 검사를 통과한 제안만 측정 |
| 저비트 파일 (GPU) | "그 레시피로 safetensors 패키지 만들고 다시 불러서 PPL 비교해줘" | `python -m tricast.pack build … --ppl` → `python -m tricast.pack run --package …` | 모든 층 비트 일치, 다시 잰 PPL 이 0.1% 안 |
| 다른 모델 기록 (GPU) | "Z-Image-Turbo 기록을 V100 에서 처음부터 다시 만들어줘" | `scripts/quantizer/zimage_tune.py` refs → table → merge → solve → evaluate → export | `validate` 통과, 판정은 [근거 문서](docs/evidence/2026-11-14_zimage_turbo.md) §1 · §5 의 규칙 그대로 |
| evals 재채점 | "튜닝 evals 를 저장된 응답으로 다시 채점해줘" | 아래 [검사](#검사) 절의 `python evals/run_tune_evals.py … --mode stored` | 저장소를 바꾸지 않고 지표만 다시 계산 |

**잘 시키는 법**
- 모델 · revision · 크기 예산(평균 비트) · 장비(CPU / GPU)를 문장에 넣는다. 빠진 값은 기본값으로 채우고, 무엇을 채웠는지 알려 준다
  (요청 해석의 `assumptions`, 레시피 파일의 주석).
- 숫자는 실행 기록과 함께 달라고 한다 ("환경 기록까지"). 기록 없는 숫자는 근거로 쓰지 않는다 (AGENTS.md §3).
- GPU 가 필요한 줄은 GPU 노드에서 시킨다. GPU 가 없는 PC 에서는 레퍼런스 백엔드(CPU)로 돌아 매우 느리다.
- 비교를 시킬 때는 판정 규칙(짝 · 검정 · 합격선)을 재기 전에 정하게 한다. 결과를 보고 더한 비교는 그렇다고 적게 한다.

**Claude 가 하지 않는 것** ([`AGENTS.md`](AGENTS.md) §3 · §4 — 시켜도 멈추고 사람에게 묻는다)
- 테스트 · 골든 데이터 · evals 판정 기준을 고쳐서 통과시키지 않는다. skip · xfail · 허용 오차 추가로 완료 조건을 좁히지 않는다.
- 출처 없는 하드웨어 프리셋이나, 요청에 없는 정밀도 · 누산 파라미터를 지어내지 않는다.
- 같은 실패가 3번 되풀이되거나 정해지지 않은 판단(동률 규칙 · 기본값 · 허용 범위)이 필요하면 멈추고, 시도한 것과 막힌 결정을 보고한다.
- 테스트 · 공유 명세 · Makefile · `.claude/` 같은 보호 파일을 고치기 전에는 훅이 사람에게 묻는다 (`TRICAST_HOOKS=off` 로 끈다).

## 더 해 보기 (선택 — Claude · GPU 가 있는 분)

분석 화면(`/autotune.html`), Quantizer 격자(`/quantizer.html`), 레이어 지도(`/layers.html`)도 같은 서버에서 열린다.

### AI 를 실시간으로 부르기

[Claude Code](https://docs.claude.com/claude-code) CLI 에 로그인한 PC 에서, 전체 설치 뒤 세션 설정 파일을 주고 띄운다.

```bash
pip install -e ".[eval,dev,app]"
python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json   # 저장소에 든 데모 세션
```

저장소에 든 세션은 ledger 를 그 세션이 닿는 280 레코드로 줄인 것이라, 새 제안의 근거 검색이 데모(전체 ledger)보다 좁다.
직접 돌린 세션이 있으면 `runs/<세션>/loop.json` 을 준다.

요청 상자의 "요청 해석"과 "Claude 에게 새 제안 받기"가 실제로 호출된다 (도구 없음 · JSON 스키마 강제 · 비용 상한).

**오프라인 재생** (네트워크 · `claude` 없이 같은 화면): 미리 녹화한 응답으로 두 버튼이 답하고, 화면에 "녹화 재생 · 실행 시각" 배지가 붙는다.
녹화된 문장은 [`docs/DEMO.md`](docs/DEMO.md) §0 에 있다. `--record <폴더>` 로 띄우면 실시간 응답을 녹화한다.

```bash
PYTHONPATH=src python -m app.server --demo --agent evals/fixtures/tune_inputs/s3150/loop.json \
    --replay app/web/demo/autotune/replay
node scripts/quantizer/demo_rehearsal.mjs /tmp/rehearsal   # 시연 6박자를 자동으로 확인 (REHEARSAL_DONE 6/6)
node scripts/quantizer/tune_app_check.mjs /tmp/tunecheck .venv/bin/python   # Worker · 한 화면 · 크기별 추천 · 측정된 편집 57개 · 평가 막대 · 결과물(크기 · 묶음) · 가짜 GPU 경로 (16/16)
```
실시간 제안은 검사까지만 하고 측정하지 않는다. `--agent` 없이 띄우면 두 버튼은 이유와 띄우는 방법을 알려 주고 저장된
기록을 계속 보여 준다.

### 명령줄로 같은 흐름 재현 (GPU 노드)

```bash
python -m app.autotune table --model Qwen/Qwen3-0.6B --revision <sha> --device cuda --split validation \
    --calibrate --methods bf16,gptq_int3,rht_gptq_int3,awq_clip_int3,hqq_int3,nf4,int8_w --mma fp32_fma --out t/table.json
python -m app.autotune solve --table t/table.json --budget-bits 403/128 --out t/auto      # 휴리스틱 (CPU, 초 단위)
python -m app.layer_profile --model Qwen/Qwen3-0.6B --device cuda --out t/profile.json   # 분포 · 희소화
python -m app.ledger ingest t --ledger runs/ledger.jsonl                                  # 수치 → 레코드 + RAG 문서
python -m app.layer_cards --table t/table.json --profile t/profile.json --out t/cards.json  # 레이어 카드 JSON
python -m app.tune_loop run --config loop.json --rounds 2 --per-round 4 --proposer claude-code   # AI 라운드
python scripts/quantizer/autotune_xfer.py --solutions t --ids auto_2.50 auto_3.00 \
    --options-from runs/<세션>/proposals/<최선> --out t/xfer                                 # AI 옵션 → 다른 예산 (측정은 GPU)
python -m app.export_autotune_demo --table t/table.json --measured t --profile t/profile.json \
    --session runs/<세션> [--transfer t/xfer] --out app/web/demo/autotune                    # 화면 데이터
```

### 모델 패키지 만들기 · 불러 쓰기 (GPU 노드)

레시피 파일 하나로 저비트 모델 파일을 만든다. 보정하면서 층마다 정수 코드를 기록하고, 모든 층을 풀었을 때 TriCast 가
곱하는 가중치와 비트 단위로 같은지 확인한 뒤에만 쓴다 (다르면 실패).

```bash
# 언어 모델: model.safetensors (2·3·4·8비트 코드 묶음 + 스케일 · 영점) · quant_config.json (레시피 원문 · SHA-256) · 토크나이저
python -m tricast.pack build --model Qwen/Qwen3-0.6B --revision <sha> --recipe recipe.yaml --out pkg --ppl
python -m tricast.pack run --package pkg --prompt "양자화를 한 문장으로 설명해 줘"     # 불러서 생성
python -m tricast.pack run --package pkg --mode codes --ppl --out pkg.run.json          # 코드만 GPU 에 두고 PPL · 메모리
```

```python
from tricast import pack
model, tokenizer = pack.load("pkg", device="cuda")          # transformers 모델, Linear 자리에 PackedLinear
```

```bash
# 검출 모델: 셋업마다 INT4 · INT8 가중치 ONNX + onnxruntime 으로 COCO mAP (CPU)
python scripts/quantizer/yolo_tune.py onnx --work <작업 폴더> --setups native,u_int4,auto_iso_u4 --threads 16
# 화면 ⑤ 의 목록 (언어 모델은 다시 잰 PPL 이 TriCast 와 0.1% 안일 때만 실린다)
python scripts/quantizer/pack_index.py --out app/web/demo/autotune/packages.json \
    --llm <패키지 폴더> --onnx yolo11n=<작업 폴더>/onnx --onnx-copy app/web/demo/autotune/packages/yolo11n
```

### 실제 비트폭의 ONNX 내보내기

모델 전체를 다시 보정하지 않고도 기존 TriCast 패키지를 변환할 수 있다. 새 출력 경로를 지정한다.
ONNX extra는 Python 3.11 이상에서 설치한다. 명령은 CPU에서도 실행할 수 있다. 설치: `python -m pip install -e ".[onnx,eval]"`.

```bash
# 기존 패키지 → ONNX (로컬 config.json, model.safetensors, quant_config.json, manifest.json 사용)
tricast export-onnx --package pkg --out deploy/model.onnx
# 또는 고정된 HF 체크포인트에 weight-only 레시피를 적용하고 직접 내보낸다.
tricast export-onnx --model Qwen/Qwen3-0.6B --revision <sha> --recipe recipe.yaml --device cpu --out deploy/new.onnx
python -m tricast.onnx_export run --onnx deploy/model.onnx --tokenizer pkg --threads 4 --prompt "The capital of France is"
```

표준 경로는 가능한 INT4/INT8 계열을 ONNX 내장 형식으로 저장한다. 3비트처럼 opset 21에 없는 형식은 8개 값을 3바이트에 묶고
그래프에서 복원한다. 성공 시 `model.onnx.manifest.json`의 `quantized_weight_bytes`는 **양자화된 가중치 코드만** 센다.
스케일·영점·비양자화 층과 그래프를 포함한 전체 크기는 `bytes`이다. 외부 데이터 파일이 있으면 `files`에 열거된 파일을 함께 옮긴다.

- 기본 모드는 정수 코드를 복원할 수 없는 층에서 중단한다. 기존 0.6B 20% 패키지의 HQQ 4층처럼 원래 가중치를 유지해야 하면
  `--allow-dense-fallback`을 명시한다. 이 층은 `fallback_layers`에 표시하며 저비트 층 수에서 제외한다.
- 가중치를 풀어낸 값과 최종 logits의 일치는 별도다. 활성값 양자화·KV 캐시·칩의 누산 규칙을 재현하거나 추론 가속을 보장하지 않는다.
  `--kernel matmul_nbits`는 선택 기능이다. 지원되는 Linear만 ORT 전용 연산으로 바꾸며, 복원 시 반올림 차이가 있는 층은 따로 기록한다.
- 실험과 검증 범위: [실제 파일 · 모델별 검증 기록](docs/evidence/2026-11-26_onnx_export.md).

### YOLO11n: 크기 고르기부터 배포 파일까지

물체 검출 모델 하나로 층별 민감도 측정 → 크기별 최적 배정 → COCO 평가 → 정수 가중치 ONNX → 다른 런타임 확인까지 이어서 실행한다.
각 단계는 `YOLO_<단계>_DONE` 또는 `YOLO_FAIL`로 끝난다. CPU만으로 실행되며, 체크포인트와 COCO val2017 경로는 `--checkpoint`·`--coco`로 준다.

```bash
python scripts/quantizer/yolo_tune.py table    --work W            # Conv 87층 × INT8/4/3, 보정 사진 128장
python scripts/quantizer/yolo_tune.py solve    --work W            # 기존 크기 3개 + 평균 4.5·5·5.5·6·7비트 배낭
python scripts/quantizer/yolo_tune.py evaluate --work W --setups auto_b500,u_int8,...   # COCO 4,872장 mAP
python scripts/quantizer/yolo_tune.py onnx     --work W2 --setups auto_b500 --more W    # 정수 ONNX + onnxruntime 재채점
python scripts/quantizer/yolo_tune.py onnx     --work W3 --setups auto_b500 --int3 int4 --more W   # TensorRT용 (INT3 → INT4 칸)
python scripts/quantizer/openvino_export.py --task detector --onnx W3/onnx_int3in4/auto_b500.onnx --gather-split-conv-inputs \
    --image a.jpg --out deploy/openvino                             # OpenVINO IR (CPU)
python scripts/quantizer/tensorrt_export.py --model yolo --onnx W3/onnx_int3in4/auto_b500.onnx --image-npy a.npy \
    --out-dir deploy/tensorrt                                       # TensorRT plan (GPU마다 다시 빌드)
```

웹 화면(⑤ 결과물)은 크기마다 ONNX 파일과 onnxruntime mAP를 보여 주고, 런타임 기록이 있는 셋업은 OpenVINO·TensorRT mAP도 함께 보인다.
크기 버튼의 "배포 추천"은 원본 대비 mAP 손실 1.0 이하인 가장 작은 Auto-tune 크기이며, 현재 기록에는 해당 크기가 없다
(곡선과 판정: [크기 스윕 기록](docs/evidence/2026-11-26_yolo_size_sweep.md)).

### 다른 추론 런타임에서 열기

원래 가중치 코드를 유지하려면 먼저 ONNX 또는 `.ort`를 사용한다. `.safetensors`라는
확장자만으로 TriCast 패키지를 일반 HF 모델처럼 열 수는 없다. 표준 Transformers·vLLM용
밀집 체크포인트와 llama.cpp용 GGUF는 **별도의 명시적 변환**이다. 런타임·모델별로
성공 범위가 다르다. [실제 파일, 변환 명령, 정확도와 실패 사례](docs/evidence/2026-11-26_runtime_interop.md).

### Target-aware Auto-tune과 압축 추론

작은 파일을 만드는 것과 추론기가 저비트 전용 커널로 압축 가중치를 실제로 실행하는 것은 다른 조건이다. 임의의 2·3·4비트·NF4 혼합 패키지를 FP로 풀었다가 표준 W4 포맷으로 **재양자화**하면 품질이 크게 떨어지므로(Qwen3-0.6B PPL `26.46 → 53.30`), TriCast 는 배포 단계에서 **Target-aware Auto-tune**을 주력 경로로 채택한다: 배포 타깃 런타임의 stock 저비트 커널이 실제로 소비하는 포맷만 후보로 측정해 층별 혼합 배정을 구한다.

```mermaid
flowchart LR
    M["원본 모델 (HF / F32 GGUF)"] --> C["타깃 네이티브 후보 측정<br/>python -m app.packed_targets<br/>(실물 GGUF Q4_K_M · Q8_0 등<br/>층별 payload 바이트 · 상대 SSE)"]
    C --> S["Target-aware 정확 배낭<br/>app.autotune solve --target<br/>(예산 bpw 안 최적 조합)"]
    S --> A["무손실 조립 · SHA 검증<br/>gguf_apply_plan.py /<br/>hf_packed_export.py"]
    A --> K["실제 저비트 커널 발화<br/>llama.cpp MUL_MAT ·<br/>vLLM GGML MMQ / Machete · Marlin"]
```

**Target-aware Auto-tune (GGUF PoC) 실행 예:**

```bash
# 1. 원본 F32 GGUF 와 타깃 후보(Q4_K_M, Q8_0 등)에서 층별 실측 크기 · 오차 표 생성
python -m app.packed_targets --reference deploy/template-f32.gguf \
    --candidate deploy/q4km.gguf deploy/q8.gguf --out deploy/gguf_table.json
# 2. 타깃 커널 후보만으로 목표 비트 예산(예: 5.75 bpw) 안의 정확 배낭 계획 생성
python -m app.autotune solve --target llama.cpp-cpu-gguf \
    --table deploy/gguf_table.json --budget-bits 23/4 --out deploy/plan_575
# 3. 이미 양자화된 실물 텐서를 재양자화 없이 조립(SHA-256 · 메타데이터 검증 포함)
python scripts/quantizer/gguf_apply_plan.py --plan deploy/plan_575/solution.json \
    --table deploy/gguf_table.json --base deploy/q4km.gguf --candidate deploy/q8.gguf \
    --out deploy/qwen3-575.gguf
```

- **범위와 구분:** `app.packed_targets`의 목적 함수는 실물 양자화 텐서의 **층별 상대 가중치 제곱오차(SSE) 합**이며, 기존 fake-quant KL 표를 전용하지 않는다. 예산은 decoder projection의 코드+스케일 기준이고 계획은 `runtime_verified=false`로 기록되며, 품질·커널 발화는 대상 런타임에서 별도로 측정한다.

**저비트 커널 발화 및 압축 추론 실측 요약** (Qwen3-0.6B H100 NVL vLLM 0.21.0 · Llama-3.2-1B · YOLO11n, 상세 조건·전체 표는 [실측 근거](docs/evidence/2026-11-26_packed_inference.md)):

| 경로 (모델) | 발화 확인된 저비트 커널 | 품질 (PPL ↓ / mAP ↑) | 상주 가중치·버퍼 | 128+8 지연 (median) | 비고 |
|---|---|---:|---:|---:|---|
| 원본 → vLLM BF16 (Qwen3-0.6B) | BF16 GEMM (기준선) | 20.9513 | 1,202.6 MB | 100.4 ms | 비교 기준 |
| 원본 → GGUF Q8_0 → vLLM / llama.cpp | **GGML MMQ/MMVQ** · CPU `MUL_MAT` | 20.9093 | 643.9 MB | 81.4 ms | 196/196층 Q8_0 확인 |
| **Target-aware GGUF 5.75 bpw** (Q4_K_M + Q8_0) | **GGML MMQ/MMVQ** · CPU `MUL_MAT` | 28.2457 | 473.9 MB | 83.0 ms | `solve --target` 혼합 배정, 196/196층 일치 |
| 원본 → HF CT W4A16 → vLLM (Qwen3-0.6B / Llama-3.2-1B) | **Machete** (H100) · **Marlin** (A100) | 29.7899 / 12.7022 | 548.9 / 1,044.0 MB | 110.1 ms (0.6B) | Transformers 기본 로더는 생성 시 BF16 밀집화 |
| 원형 TriCast 20% 혼합 패키지 (`--mode tiled`) | 행 타일 256행 복원 + FP32 Linear (커널 아님) | 26.4436 | CUDA 할당 **−76.3%** (피크 −56.3%) | — | 2·3·4비트·NF4 혼합 코드 원본 수치 보존 경로 |
| YOLO11n 혼합 ONNX → ORT / OpenVINO / TensorRT | FP Conv + 정수 가중치 (`auto_b500` 31%) | mAP 31.07 (3런타임 일치) | — | — | 정수 `QLinearConv`(87/87)는 AP −5.44 pp로 보류 |

| 목적 | 경로 |
|---|---|
| Target-aware GGUF 혼합 배정 | `python -m app.packed_targets` → `python -m app.autotune solve --target llama.cpp-cpu-gguf …` → `scripts/quantizer/gguf_apply_plan.py`. 실물 GGUF 후보만으로 배정해 재양자화 없이 llama.cpp · vLLM에서 실행한다. |
| NVIDIA에서 표준 W4 서빙 | `python scripts/quantizer/hf_packed_export.py --original-hf "$SRC" --out deploy/w4` → stock vLLM이 읽는 BF16 활성·대칭 group-128 W4 체크포인트(H100 Machete · A100 Marlin 발화). 압축 상주가 목적이면 기본 Transformers 로더 대신 검증된 vLLM 경로를 쓴다. |
| 같은 W4를 CPU에서도 사용 | 공식 llama.cpp 변환기로 **같은 원본**의 F32 GGUF를 만든 뒤 `python scripts/quantizer/hf_packed_gguf.py --original-hf "$SRC" --checkpoint deploy/w4 --template "$F32_GGUF" --llama-cpp "$LLAMA_CPP" --out deploy/w4.gguf`. Q4_0 블록으로 재배치 후 복원 가중치를 대조한다. |
| 기존 TriCast 혼합 코드·층별 변환 유지 | `python -m tricast.pack run --package "$PACK" --device cuda --mode tiled --tile-rows 256 --prompt 'A triangle has'`. 전체 projection을 풀지 않고 출력 행 타일 단위로 곱한다(저비트 전용 커널 아님). |
| CPU에서 검출 모델 실행 | `scripts/quantizer/yolo_packed_int8.py`는 YOLO11n ONNX의 Conv 코드를 부호 있는 INT8로 보존하고 활성값을 보정해 ORT CPU `QLinearConv`로 실행한다(정확도·RSS 트레이드오프로 기본값은 FP Conv 유지). |

생성 예: `python examples/generate_packed.py deploy/w4 --prompt "What is 2+2?"` (vLLM CUDA). 기존 혼합 패키지의 재양자화는 `--allow-requantization`을 명시해야 하며 기본값에서 제외한다. [실제 모델·실행 명령·선택 기준](docs/evidence/2026-11-26_packed_inference.md).

### 검사

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 make check                    # ruff + CPU 테스트 (hqq 와 스레드: 설치와 빠른 시작)
make test-app                                                     # 웹 앱 · Auto-tune · 튜닝 루프 테스트
node scripts/quantizer/autotune_check.mjs out python <table.json>  # 브라우저 배낭 = Python 배낭 (예산별)
python evals/run_tune_evals.py --table evals/fixtures/tune_inputs/table.json \
    --ledger evals/fixtures/tune_inputs/ledger.jsonl --fixture s3150=evals/fixtures/tune_inputs/s3150 \
    --mode stored --from-run 2026-11-09T0054 --only r_c1,r_i1 --change re-grade --golden n/a --out /tmp/tricast_evals   # 튜닝 evals 재채점 (LLM 호출 없음, 저장소를 바꾸지 않음, evals/EVAL_DESIGN.md §9)
```


## 저장소 표준 구조와 이 저장소의 파일

강의 작성지침의 「저장소 표준 구조」와 이름이 다른 파일은 아래가 정확한 위치다. 평가 대상 브랜치는 기본 브랜치
`quantizer_develop` 이다. **굵게** 적은 것이 지금 제품(Auto-tune)의 산출물이다.

| 표준 위치 | 이 저장소 | 비고 |
|---|---|---|
| `README.md` 실행 방법 | 이 파일의 [설치와 빠른 시작](#설치와-빠른-시작) · [MVP 사용자 가이드](#mvp-사용자-가이드) · [핵심 시나리오](#핵심-시나리오--입력--기대-결과--관련-ac-테스트용) | 실행 환경 · 설치 · 명령, 시나리오마다 입력 · 기대 결과 · AC |
| `docs/SPEC.md` (MVP 표시) | [`docs/SPEC.md`](docs/SPEC.md) §6 의 MVP 열 | ● 31개 (AC1–AC11 · AC13–AC32), AC12 는 MVP 제외 |
| `docs/ARCHITECTURE.md` | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 같은 위치 |
| `src/<패키지>/` | [`src/tricast/`](src/tricast/) (양자화 · 에뮬레이션 엔진) · [`app/`](app/) (웹 화면 · Auto-tune · 튜닝 루프) | |
| `data/seed/` (예시 데이터) | [`app/web/demo/`](app/web/demo/) (기록된 측정 · 화면 데이터) · [`evals/fixtures/`](evals/fixtures/) (평가 입력) · [`tests/data/`](tests/data/) (골든 벡터) | 파일 목록은 [추가 안내](#추가-안내)의 샘플 데이터 |
| `tests/harness/golden_cases.yaml` | [`golden_cases.yaml`](tests/harness/golden_cases.yaml) (AC1–AC6, 엔진) · [`golden_compare.yaml`](tests/harness/golden_compare.yaml) (AC13 · AC14) · **[`golden_tune.yaml`](tests/harness/golden_tune.yaml)** (AC24 · AC28) | 케이스마다 `ac`, 정상 · 경계 · 금지 분류는 각 파일 머리와 `- id:` 줄 주석 (compare 는 `kind`) |
| `tests/test_<기능>_golden.py` | [`tests/test_golden.py`](tests/test_golden.py) · [`tests/test_compare_golden.py`](tests/test_compare_golden.py) · **[`tests/test_tune_golden.py`](tests/test_tune_golden.py)** | 케이스 파일을 읽어 구현 함수를 호출한다. skip 은 GPU 전용 1건뿐 |
| `docs/prompts/delegation_<기능>.md` (결함 주입) | [`delegation_golden_harness.md`](docs/prompts/delegation_golden_harness.md) (golden_cases) · [`delegation_compare.md`](docs/prompts/delegation_compare.md) §3-3 (compare) · **[`delegation_tune.md`](docs/prompts/delegation_tune.md)** (tune) · [`delegation_evals.md`](docs/prompts/delegation_evals.md) §1-2 (evals 러너 오답 주입) | 바꾼 파일 · 바꾼 내용 · 실패한 케이스 표 |
| `AGENTS.md` 와 에이전트 하니스 | [`AGENTS.md`](AGENTS.md) · [`CLAUDE.md`](CLAUDE.md) · `.claude/` (명령 `/check` · `/golden`, 보호 파일 훅) | |
| `evals/EVAL_DESIGN.md` | **[`evals/EVAL_DESIGN.md`](evals/EVAL_DESIGN.md)** | 지표마다 AC · 계산 방법 · 합격선 (§1) |
| `evals/evalset.jsonl` | **[`evals/tune_evalset.jsonl`](evals/tune_evalset.jsonl)** (36 케이스, 6 범주; 과거 35건과 구분) | `evals/evalset.jsonl` 은 v1 (10월 요청 파싱, AC6) |
| `evals/judge_prompt.md` | **[`evals/tune_judge_prompt.md`](evals/tune_judge_prompt.md)** | `evals/judge_prompt.md` 는 v1 참고 루브릭 |
| `evals/run_evals.py` | **[`evals/run_tune_evals.py`](evals/run_tune_evals.py)** | `evals/run_evals.py` 는 v1 러너 |
| `evals/results/` | [`evals/results/`](evals/results/) — `<run_id>.json` (케이스별 출력 · 판정) · [`history.csv`](evals/results/history.csv) (실행 이력) | v1 결과는 `2026-10-01.json` |
| `evals/judge_labels.jsonl` | [`evals/judge_labels.jsonl`](evals/judge_labels.jsonl) (사람 라벨 47 판정) | judge 일치율 0.766 (목표 0.80 미달 → judge 지표 A8 · B8 보류): `history.csv` 의 `judge_agreement` 열 · [`2026-11-08T0104_agreement.json`](evals/results/2026-11-08T0104_agreement.json) |

## 문서 지도

| 무엇 | 경로 |
|---|---|
| 왜 만드는가 — 문제 정의서 | [`docs/PROBLEM.md`](docs/PROBLEM.md) |
| 무엇을 만드는가 — 제품 스펙과 수용 기준 (AC1–AC32) | [`docs/SPEC.md`](docs/SPEC.md) |
| 기술 타당성 스파이크 — 비트 정확 에뮬레이션과 속도 · 레이어 국소 지표 · Auto-tune | [`cuda_core_bit_exact_emulation.md`](docs/spikes/cuda_core_bit_exact_emulation.md) · [`2026-10-13_layer_sqnr_proxy.md`](docs/spikes/2026-10-13_layer_sqnr_proxy.md) · [`2026-10-13_autotune_mckp.md`](docs/spikes/2026-10-13_autotune_mckp.md) |
| Quantizer 측정 기록 (실행 · 해시) | [`docs/evidence/2026-10-13_quantizer_runs.md`](docs/evidence/2026-10-13_quantizer_runs.md) |
| 같은 크기 여러 벤치마크 · 모델 패키지 · 이미지 생성 기록 | [`docs/evidence/2026-11-12_tune_benchmarks.md`](docs/evidence/2026-11-12_tune_benchmarks.md) · [`docs/evidence/2026-11-13_model_packages.md`](docs/evidence/2026-11-13_model_packages.md) · [`docs/evidence/2026-11-14_zimage_turbo.md`](docs/evidence/2026-11-14_zimage_turbo.md) |
| 인터뷰 · 관찰 · Job Story | [`docs/research/interviews.md`](docs/research/interviews.md) |
| 도메인 온톨로지 (정본 YAML / 분석) | [`docs/ontology.yaml`](docs/ontology.yaml) · [`docs/ontology.md`](docs/ontology.md) |
| 코딩 에이전트 규칙 · 용어집 | [`AGENTS.md`](AGENTS.md) (Claude Code 는 [`CLAUDE.md`](CLAUDE.md) 가 import) |
| 구조화 출력 스키마 · 파싱 프롬프트 | [`src/tricast/schemas/`](src/tricast/schemas/) · [`src/tricast/prompts/parse_query.md`](src/tricast/prompts/parse_query.md) |
| 골든 케이스 · 골든 테스트 | [`tests/harness/golden_cases.yaml`](tests/harness/golden_cases.yaml) · [`tests/test_golden.py`](tests/test_golden.py) · [`tests/harness/golden_compare.yaml`](tests/harness/golden_compare.yaml) · [`tests/test_compare_golden.py`](tests/test_compare_golden.py) · [`tests/harness/golden_tune.yaml`](tests/harness/golden_tune.yaml) · [`tests/test_tune_golden.py`](tests/test_tune_golden.py) |
| 위임 프롬프트 원본 · 검증 루프 기록 | [`docs/prompts/delegation_compare.md`](docs/prompts/delegation_compare.md) (AC13, 지침 순서 한 사이클) · [`docs/prompts/delegation_examples.md`](docs/prompts/delegation_examples.md) · [`docs/prompts/wave1/`](docs/prompts/wave1/) · [`docs/prompts/delegation_pack.md`](docs/prompts/delegation_pack.md) (AC30 · AC31, 교차 검토 포함) · [`docs/prompts/delegation_zimage.md`](docs/prompts/delegation_zimage.md) (AC32) |
| 골든 하니스 결함 주입 검사 · 용어집 작동 확인 | [`docs/prompts/delegation_golden_harness.md`](docs/prompts/delegation_golden_harness.md) · [`docs/prompts/delegation_tune.md`](docs/prompts/delegation_tune.md) (튜닝 골든) · [`docs/prompts/glossary_check.md`](docs/prompts/glossary_check.md) |
| RAG 설정 · evals 안내 | [`config/rag.yaml`](config/rag.yaml) · [`evals/README.md`](evals/README.md) (v2 = 지금 제품, v1 = 10월 요청 파싱) |
| 웹 앱 (TriCast Studio · Quantizer · 레이어 지도 · Auto-tune) | [`app/README.md`](app/README.md) · [`app/web/autotune.html`](app/web/autotune.html) |
| 아키텍처 — 모듈 경계 · 데이터 흐름 · 불변식 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| 중간평가 2 시연 시나리오 · QA 기록 | [`docs/DEMO.md`](docs/DEMO.md) · [`docs/QA.md`](docs/QA.md) |
| 튜닝 evals — 지표 · 데이터셋 · judge · 러너 위임 | [`evals/EVAL_DESIGN.md`](evals/EVAL_DESIGN.md) · [`evals/tune_evalset.jsonl`](evals/tune_evalset.jsonl) · [`evals/tune_judge_prompt.md`](evals/tune_judge_prompt.md) · [`docs/prompts/delegation_evals.md`](docs/prompts/delegation_evals.md) |
| 구현 · 검증 상태의 원천 | [`support_matrix.yaml`](support_matrix.yaml) |

## 검증 상태 (`support_matrix.yaml` 기록)

- 독립 구현 대조: NADPE MMA-Emu CUDA 골든 벡터 **1,716건 전부 비트 일치** (FP8 1,200 · NVFP4 172 · MXFP4 344; A100 · V100)
- Triton 커널 = 정확 레퍼런스 (fp64 · int64 · Fraction) 비트 일치 — GPU 스위트 896 passed (H200)
- 실제 칩 대조: H200 WGMMA **141건 중 140건 일치**, 1건(FP32-C 직접 입력) 불일치 — native 비트 일치는 미검증
- 프리셋 8종 모두 출처(`provenance`) 보유. 실제 칩 확인은 Hopper 일부뿐이며 나머지는 출처 기반
- 전체 재실행 (2026-10-09, geneva A100): lint 통과 · CPU 2,274 passed (2 skipped) · GPU 스위트 + 골든 945 passed
  (1 skipped) · 앱 161 passed — [실행 기록](docs/evidence/2026-10-09_full_check.md)
- 슬라이드 6 의 코드 줄 수: 빈 줄 · 주석 · 괄호만 있는 줄을 빼고 센 값이다. Tri-Cast 레시피 `fp8_f7_lowacc.yaml` 18줄,
  NADPE 공개 에뮬레이터의 FP8 경로 (core 6개 · `fp8_e4m3.cuh` · `scaled_fp8_mm.cuh` · `fp8_gemm_kernels.cu`) 는
  [`scripts/bench/count_code_lines.py`](scripts/bench/count_code_lines.py) 로 다시 세면 1,316줄이다 (슬라이드 1,296줄, 감소율은 둘 다 98.6%)
- 슬라이드 4 의 "로그 9·10" 은 2026-10-01 인터뷰 기록의 번호다 — 현재 [인터뷰 기록](docs/research/interviews.md)의 로그 01·02

## 참고 자료

누산 모델과 하드웨어 프리셋은 NADPE 논문의 정의와 값을 따른다 — J. Kim, C. Kim, J. Park, "Not All Dot Products
Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps", MICRO'26, artifact
[doi:10.5281/zenodo.21505180](https://doi.org/10.5281/zenodo.21505180). 수 형식(OCP MX v1.0, FP8, NVFP4), 양자화
방식(GPTQ, AWQ, SmoothQuant, QuaRot, KIVI), 평가 도구·데이터·모델의 1차 자료와 각 자료를 따르는 코드 위치는
[`docs/SPEC.md` 참고 자료](docs/SPEC.md#참고-자료)에 있다.

## 라이선스

[MIT](LICENSE). 모델 가중치와 데이터셋은 각 배포처의 라이선스를 따른다 (Llama 3.2 Community License 등).
