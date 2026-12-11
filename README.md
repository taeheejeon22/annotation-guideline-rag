# 주석 지침 RAG와 SFT 비교 실험 코드

논문 「주석 지침은 LLM 기반 언어 주석에 유효한가? SFT 적용 여부에 따른 지침 RAG의 효과를 중심으로」의 실험 코드다. 형태 분석(과제 1), 구문 분석(과제 2), 개체명 분석(과제 3)에서 로컬 모델(Gemma 4 12B, Qwen 3.8 27B)의 Vanilla, Vanilla+RAG, SFT, SFT+RAG(추가 조건 RAFT, RAFT+RAG)와 프론티어 모델(GPT-5.6 Sol, GPT-6 Astra)의 Vanilla, Vanilla+RAG를 같은 평가 문장으로 비교한다.

## 공개 범위

| 공개 | 공개하지 않음 |
|---|---|
| 조항 분할, 과제별 조항 선별과 선별 조항 고정, 데이터 분할·문장 추출, 학습, 추론, 채점, 부트스트랩 검정 코드 | 말뭉치 원문과 이를 포함하는 자료(국립국어원 모두의 말뭉치 이용 약관) |
| 과제별 프롬프트(`src/annotation_experiment/task*_prompt.py`, 조건별 전문은 `prompts/`) | 지침 Markdown과 지침 조항 파일(공공누리 이용 조건, 만드는 방법은 「지침 조항」), 우리말샘 색인 |
| 조항 선별이 읽는 대응표(`RAG/*_routes.json`, `RAG/*_tagset.json`, `RAG/task_3/`) | 학습된 가중치(LoRA 어댑터, 하나에 250~450MB). (공개 코드로 직접 학습 가능) |
| 학습·검증·평가 자료의 문서·문장 ID(`lists/ids_*.tsv`), 문장별로 제시한 조항 번호(`lists/clauses_*.tsv`), 분할별 태그 빈도(`lists/tags_*.tsv`) | 모델 출력물 |
| 판정 조항 투입 실험의 대상 목록(`lists/judged_clause/`, ID·위치·조항 번호만) | 오류 검토 시트 |
| 실행 설정(`configs/`: 학습 36회, 추론, 프론티어 호출)과 실행 환경(`requirements-host.lock`, `docker/`) | |
| 동작 확인용 가상 표본 자료 생성기(`sample_data/`), 전체 과정 체험 노트북(`notebook/`) | |

## 공개 항목과 위치

| 항목 | 위치 |
|---|---|
| (1) 조항 분할·검색·학습·추론·평가·부트스트랩 코드 | 분할 `RAG/segmentation/`, 검색(조항 선별) 아래 (2), 학습·추론 `src/annotation_experiment/task*_engine*.py`·`scripts/train_evidence_sft.py`·`scripts/run_*.py`, 평가 `src/annotation_experiment/format_v2.py`·`task*_evaluation.py`·`task1_morphology_v2.py`, 부트스트랩·Holm `scripts/analysis/reanalysis.py`(`bootstrap`, `holm`)와 `seed_mean.py`·`cluster_extra.py`·`raft_table.py` |
| (2) 과제별 프롬프트 원문과 조항 선별 규칙 | 프롬프트: 과제·조건별 전문은 `prompts/task*.md`(지침·입력 자리 표시, 코드에서 생성: `prompts/export_prompts.py`), 원본은 `src/annotation_experiment/task1_prompt.py`·`task2_prompt.py`·`task3_prompt.py`의 `PROMPT`(RAG 조건은 같은 프롬프트에 조항을 덧붙임, RAFT 입력 배치는 `scripts/train_evidence_sft.py`의 `esft_messages`). 선별 규칙: 형태 분석 `src/annotation_experiment/task1_retrieval_v3.py`(`select_sections`, 정렬 순위 `MORPH_RANK`)와 `RAG/chatbot.py`·`RAG/morph_route.py`·`RAG/tag_route.py`·`RAG/example_route.py`(직통), `RAG/retriever.py`(`search`, RRF)·대응표 `RAG/mp2019_*.json`; 구문 분석 `src/annotation_experiment/guideline_rag.py`의 `dp_sections`(조항 활성화 규칙 22개); 개체명 분석 `src/annotation_experiment/task3_rag.py`(숫자·단위 규칙 `NUMBER_UNITS`, 예시 직통 `example_label_units`, Kiwi BM25 `Retriever.select`)·대응표 `RAG/task_3/` |
| (3) 데이터 분할의 문서·문장 ID와 시드 | `lists/ids_*.tsv`, 시드는 아래 「설정」 |
| (4) 평가 문장별로 선별·제시된 조항 번호 | `lists/clauses_*.tsv`(train·dev·test 전체, 무작위 조항 조건 포함) |
| (5) 학습 설정 파일 | `configs/training.json`(학습 36회: 최대 길이, LoRA, 학습률, 시드, 손실, 소요 시간, 라이브러리 판), `configs/inference.json`(추론 최대 길이·최대 생성 길이·디코딩) |
| (6) 프론티어 모델의 API 호출 일자와 모델 버전 | `configs/frontier.json`(요청 모델명, 응답에 기록된 모델명, 사고 강도, temperature, 출력 상한, 응답 일자, 요청 수) |
| LoRA 어댑터, 모델 출력물 | 공개하지 않음(위 「공개 범위」). 어댑터는 공개 코드와 `configs/training.json`으로 다시 학습할 수 있다 |

## 코드 구조

```
 말뭉치 JSON ──scripts/prepare_task*_data──▶ data/task*/  문서 단위 8:1:1 분할, 문항·정답, manifest(SHA-256)
 지침 보고서 ──RAG/segmentation/──────────▶ RAG/*_guideline_chunks_enriched_norm.jsonl  조항 단위
                     │
                     ▼
 scripts/build_*_evidence ──▶ 선별 조항 고정: 문항마다 제시 조항과 그 글(evidence_{train,dev,test}.jsonl)
                     │          모든 RAG 조건이 같은 파일을 읽는다
                     ├─ Vanilla               scripts/run_task1_vanilla_v2.py, run_task2_vanilla.py
                     ├─ Vanilla+RAG           scripts/run_vanilla_rag_frozen.py
                     ├─ SFT, SFT+RAG          scripts/train_evidence_sft.py --baseline
                     ├─ RAFT, RAFT+RAG        scripts/train_evidence_sft.py
                     ├─ 과제 3 여섯 조건      scripts/run_task3.py
                     └─ 프론티어 두 조건      scripts/frontier_batch.py, task3_frontier_batch.py
                     │  문항당 생성 1회(greedy), 첫 출력을 JSONL 로그에 기록
                     ▼
 채점: format_v2(형식 실패 기준) + task*_evaluation ──▶ scripts/rescore_format_v2.py
                     ▼
 검정·표: scripts/analysis/ (대응 부트스트랩, 문서 단위 군집 부트스트랩, Holm, 세 시드 평균) ──▶ 논문 표
```

| 단계 | 과제 1 형태 | 과제 2 구문 | 과제 3 개체명 |
|---|---|---|---|
| 데이터 분할 | `task1_data_v3.py` | `task2_data.py` | `task3_data.py` |
| 프롬프트·출력 해석 | `task1_prompt.py`, `task1_morphology_v2.py` | `task2_prompt.py` | `task3_prompt.py` |
| 조항 선별 | `task1_retrieval_v3.py` + `RAG/` 지침 검색기 | `guideline_rag.py` | `task3_rag.py` + `RAG/task_3/` |
| 선별 조항 고정 | `scripts/build_task1_evidence_sft.py` | `scripts/build_evidence_sft_data.py` | `scripts/build_task3_evidence.py` |
| 모델 적재·생성·학습 | `task1_engine_v2.py` | `task2_engine.py`(적재·생성은 과제 1 엔진) | `task3_engine.py`, `sft_tokenize.py` |
| 채점 | `task1_morphology_v2.py`, `format_v2.py` | `task2_evaluation.py`, `format_v2.py` | `task3_evaluation.py`, `format_v2.py` |
| 결과 내보내기 | `task1_reporting_v2.py` | `task2_reporting.py` | `task3_reporting.py` |

`src/annotation_experiment/` 아래 모듈은 모델 없이 불러올 수 있고(엔진만 torch·Unsloth를 늦게 불러온다), `scripts/`는 그 모듈을 묶어 한 단계씩 실행한다. `variants.py`는 소규모 학습(1,000·5,000문장)의 고정 순열 부분집합을 정한다.

```
src/annotation_experiment/   위 표의 모듈
scripts/                     데이터 준비, 선별 조항 고정, 조건별 실행, 프론티어 Batch 실행, 1차 집계
scripts/analysis/            논문 표의 집계·검정(시드 평균, Holm, 문서 단위 군집 부트스트랩), 추가 조건, Kiwi 기준선, 판정 조항 투입
RAG/                         과제 1 조항 검색기(지침 챗봇 코드, L1: 조항 본문만 반환, LLM 미사용)와 대응표, 과제 3 대응표(task_3/)
RAG/segmentation/            조항 분할·표지 부착 코드(지침 Markdown은 직접 만들어 이 폴더에 둔다)
prompts/                     과제·조건별 프롬프트 전문(코드에서 생성)
configs/                     실행 설정(학습, 추론, 프론티어 호출)
docker/                      과제 1·2 기본 SFT·RAFT 학습 컨테이너
lists/                       ID·조항 번호·태그 빈도 목록, 그 생성 스크립트, 제시 조항 대조(check_evidence.py)
sample_data/                 가상 표본 자료 생성기
notebook/                    가상 표본으로 전체 과정을 돌려 보는 노트북
```

## 환경

- Python 3.12. 실험 환경은 `requirements-host.lock`에 고정했다(transformers는 고정 커밋, CUDA 12.8 PyTorch).
  `python3.12 -m venv .venv && .venv/bin/pip install --no-deps -r requirements-host.lock && .venv/bin/pip install -e ".[rag]" --no-deps`
  (`--no-deps`가 필요하다. 파일이 실험 환경 전체를 고정한 목록이고, unsloth가 선언한 transformers 범위(≤5.5.0) 때문에 의존성 풀이를 거치면 고정 커밋을 설치하지 못한다.)
- 과제 1·2의 기본 SFT(시드 22)와 RAFT는 `docker/Dockerfile.sft` 컨테이너에서 학습·평가했고, 나머지는 위 호스트 환경에서 돌렸다(`configs/training.json`의 `environment`). 라이브러리 판은 같지만, 같은 어댑터라도 환경이 바뀌면 greedy 첫 출력이 일부 문항에서 달라진다(과제 1 Gemma 4 12B SFT를 호스트에서 다시 생성했을 때 첫 출력 일치 1,224/1,250문장, SFT+RAG 1,197/1,250문장).
- Kiwi는 과제마다 판이 다르다. 과제 1 조항 선별과 Kiwi 기준선은 kiwipiepy 0.23.2로 돌렸다(검색 설정에 판 번호가 고정되어 있어 다른 판이면 중단한다). 과제 3 조항 선별은 위 환경의 0.24.0으로 돌렸다(제시 조항 폴더의 `manifest.json`에 판이 남는다). 0.23.2는 따로 설치하고, 과제 1 조항 선별과 Kiwi 기준선을 돌릴 때만 경로 앞에 둔다.
  `.venv/bin/pip install --no-deps --target .kiwi-0.23.2 kiwipiepy==0.23.2 kiwipiepy_model==0.23.0`
- 학습·추론은 GPU 한 장(모델당)에서 Unsloth 4비트 적재로 돌렸다. 모델 가중치 위치는 `HF_HOME`(또는 `HF_MODEL_HOME`)으로 정한다.
- 학습 중 최대 GPU 메모리는 아래와 같다. 값은 PyTorch 할당량(`torch.cuda.max_memory_allocated`, `configs/training.json`의 `peak_vram_bytes`, GB = 10⁹바이트)이고, 세 과제를 합친 범위다. nvidia-smi로 보는 사용량은 이보다 크다(아래 노트북에서는 1.7GB 더 컸다). 실험은 RTX 5090(32GB)에서 돌렸고, 최대는 Qwen 3.8 27B RAFT의 31.3GB다.

  | 모델 | SFT (15회) | RAFT (3회) |
  |---|---|---|
  | Gemma 4 12B | 10.3–11.5GB | 15.5–17.2GB |
  | Qwen 3.8 27B | 25.0–26.0GB | 29.4–31.3GB |
- GPU 연산 결과는 GPU 기종, NVIDIA 드라이버, CUDA 판에 따라 달라질 수 있다. 위 고정 목록으로 같은 라이브러리를 설치해도, 다른 하드웨어에서는 학습한 어댑터와 greedy 출력이 실험 때와 완전히 같게 재현되지 않을 수 있고 점수도 조금 달라질 수 있다.
- 프론티어 모델 호출은 `.env`의 `OPENAI_API_KEY`를 읽는다.

## 자료 준비

### 말뭉치

국립국어원 모두의 말뭉치에서 내려받아 아래 위치에 둔다. ID 목록과 코드로 같은 실험 자료를 다시 만들 수 있다.

| 과제 | 말뭉치 | 위치 |
|---|---|---|
| 형태 분석 | 형태 분석 말뭉치(버전 1.1) 문어 `NXMP1902008040.json` | `data/1_NIKL_MP/written/` |
| 구문 분석 | 구문 분석 말뭉치(버전 2.0) `NXDP1902103231.json` | `data/2_NIKL_DP/` |
| 개체명 분석 | 개체명 분석 및 개체 연결 말뭉치 2022(버전 1.1) `NLEL2202211219.json` | `data/3_NIKL_EL_2022/` |

```bash
export PYTHONPATH=src                     # 아래 모든 블록에 필요하다
( set -e
python scripts/prepare_task1_data_v3.py   # data/task1/morphology-written-v3-json-eojeols/
python scripts/prepare_task2_data.py      # data/task2/dependency-written-v1/
python scripts/prepare_task3_data.py      # data/task3/ner-written-v1/
)
```

문서 단위 8:1:1 분할 후 학습 10,000 · 검증 1,250 · 평가 1,250문장을 뽑는다(시드 22). 각 폴더의 `dataset_manifest.json`에 원천 파일과 산출 파일의 SHA-256이 남는다. 만든 자료의 문항은 `lists/ids_*.tsv`와 대조할 수 있다(`item_id`는 문장 ID의 SHA-256 앞 20자이고, 형태 분석은 문장 종결 부호까지 이어지는 인접 문장을 한 문항으로 묶은 경우 문장 ID들을 `|`로 이어 해시한다).

### 지침 조항

RAG 조건은 조항 단위로 나눈 지침 파일을 읽는다. 위치는 `RAG/mp2019_guideline_chunks_enriched_norm.jsonl`(형태), `RAG/dp2021_guideline_chunks_enriched_norm.jsonl`(구문), `RAG/task_3/el2022_guideline_chunks_enriched_norm.jsonl`(개체명)이다. 세 파일은 실험에 쓴 지침 Markdown(`RAG/segmentation/지침원본_{형태분석,구문분석,개체분석}.md`, 조항 제목 규약 `#+ 번호 제목`)에서 `RAG/segmentation/build_chunks_from_md.py`로 만든다.

지침 Markdown은 국립국어원 보고서의 공공누리 이용 조건(형태 분석 지침은 제4유형, 변경금지) 때문에 저장소에 넣지 않았다. 실험에 쓴 지침과 Markdown을 만든 과정은 아래 표와 같고, 보고서 PDF는 공식 페이지에서 받을 수 있다.

| 과제 | 지침 | Markdown 수록 범위와 만든 과정 | 공식 페이지 |
|---|---|---|---|
| 형태 분석 | 김일환 외(2019), 『형태 분석 말뭉치 구축』, 국립국어원. 제3장 2절 형태 분석 말뭉치 구축 지침 | 해당 지침. 보고서 PDF를 `build_old_chunks.py --task MP`와 `enrich_all.py --edition old --task MP`로 나누고 줄바꿈을 정규화한 조항 파일을 Markdown으로 옮겼다 | [국립국어원](https://www.korean.go.kr/front/reportData/reportDataView.do?report_seq=1012) (공공누리 제4유형) |
| 구문 분석 | 임성모 외(2020), 『구문 분석 말뭉치 구축』, 국립국어원. 제3장 2절 구문 분석 말뭉치 구축 지침 | 해당 지침. 형태 분석과 같은 과정(`--task DP`) | [국립국어원](https://www.korean.go.kr/front/reportData/reportDataView.do?report_seq=1043) (공공누리 제1유형) |
| 개체명 분석 | 차정원 외(2022), 『2022년 말뭉치 개체명 분석 및 개체 연결』 용역 보고서 v7.0 최종본, 국립국어원. 부록 1 개체명 분석 지침(ver. 2.5) | 부록 1과 부록 2 개체 연결 지침(7절). 프롬프트에 제시한 것은 부록 1뿐이다(`lists/clauses_ner.tsv`에 7절 없음). 보고서 PDF를 kordoc 4.22.15로 Markdown으로 바꾸고 제목 줄의 번호·깊이 등을 정리했다 | [국립국어원](https://www.korean.go.kr/front/reportData/reportDataView.do?report_seq=1127) (공공누리 제1유형) |

```bash
( set -e
cp RAG/mp2019_tagset.json RAG/dp2021_tagset.json RAG/task_3/el2022_tagset.json RAG/segmentation/   # 표지 사전을 같은 폴더에 둔다
for T in MP DP EL; do python RAG/segmentation/build_chunks_from_md.py --task $T; done                # RAG/segmentation/*_rev_guideline_chunks_enriched.jsonl
cp RAG/segmentation/mp2019_rev_guideline_chunks_enriched.jsonl RAG/mp2019_guideline_chunks_enriched_norm.jsonl
cp RAG/segmentation/dp2021_rev_guideline_chunks_enriched.jsonl RAG/dp2021_guideline_chunks_enriched_norm.jsonl
cp RAG/segmentation/el2022_rev_guideline_chunks_enriched.jsonl RAG/task_3/el2022_guideline_chunks_enriched_norm.jsonl
)
```

- 실험 파일은 같은 명령에 `--promote`를 주어 만들었다. `--promote`는 같은 폴더의 기존 조항 파일에서 보고서 쪽수(`report_pages`)를 물려받고 `edition`·`source`를 바꾼다. 세 필드는 제시 지침 글에 들어가지 않는다.
- PDF에서 조항을 나누는 코드(`build_old_chunks.py`, `pdftotext` 필요)와 표지 명칭을 붙이는 코드(`enrich_all.py`, 구판 지침은 `--edition old`)도 넣었다. 줄바꿈 정규화와 Markdown으로 옮기는 단계의 스크립트는 남아 있지 않다.
  - 보고서 PDF는 위 공식 페이지에서 받아, 한 폴더에 `(구) 최종 보고서_형태 분석 말뭉치 구축.pdf`(179쪽)와 `(구) 구문 분석 말뭉치 구축.pdf`(104쪽)라는 이름으로 둔다. 코드는 형태 76–158쪽, 구문 64–90쪽을 읽는다.
  - 코드와 파일 이름의 `dp2021`, `year=2021`은 실험 때 붙인 식별자라 그대로 두었다. 보고서의 발행연도는 위 표대로 2020이다.
  ```bash
  ( set -e
  cp RAG/mp2019_tagset.json RAG/dp2021_tagset.json RAG/segmentation/
  GUIDELINE_PDF_DIR="/path/to/reports" python RAG/segmentation/build_old_chunks.py --task MP,DP   # RAG/segmentation/{mp2019,dp2021}_guideline_chunks.jsonl
  python RAG/segmentation/enrich_all.py --edition old --task MP,DP                                # *_guideline_chunks_enriched.jsonl
  )
  ```
- 과제 1의 제시 조항 레코드에는 `RAG/` 코드·표의 해시(`bundle_sha256`)가 들어간다. 공개본은 주석을 정리해 이 해시가 실험 때와 다르다. 다시 만든 제시 조항이 실험 때와 같은지는 `lists/clauses_*.tsv`의 조항 번호와 `evidence_sha256`(제시한 지침 글의 해시)로 대조한다: `python lists/check_evidence.py morphology runs/task1/evidence_sft/v4`(구문은 `dependency runs/task2/evidence_sft/v3`, 개체명은 `ner data/task3/ner-written-v1/evidence/v2`).

## 실행 순서

모든 명령은 저장소 최상위에서 `PYTHONPATH=src`로 실행한다. 여러 줄 명령 블록은 `( set -e … )`로 묶었다. 한 명령이 실패하면 블록의 나머지를 실행하지 않고 그 실패 코드로 끝난다. 생성은 greedy 방식이며 표에는 문항의 첫 출력을 쓴다(과제 1·2의 SFT·RAFT 평가 스크립트는 형식 실패 때 한 번 더 묻고 그 답을 `analysis`에 따로 남기지만, 표에는 `analysis_first`만 쓴다).

### 1. 선별 조항 고정 (GPU 불필요)

문장마다 제시할 조항을 실험 전에 한 번 선별해 그 조항과 지침 글을 파일로 고정한다. 모든 RAG 조건(Vanilla+RAG, SFT+RAG, RAFT+RAG, 프론티어+RAG)은 검색을 다시 하지 않고 이 파일을 읽으므로, 같은 문장에는 같은 조항이 제시된다. 학습 자료의 제시 조항은 RAFT 학습용으로 자기 조항 80% · 다른 문장의 조항 10% · 조항 없음 10%로 섞는다. 코드와 파일 이름의 `evidence`는 이 제시 조항(지침 글)을 가리킨다.

```bash
( set -e
PYTHONPATH=.kiwi-0.23.2:src python scripts/build_task1_evidence_sft.py --workers 12   # 과제 1: runs/task1/evidence_sft/v4/ (문항당 8,000자, 조항당 1,500자)
python scripts/build_evidence_sft_data.py --task 2        # 과제 2: runs/task2/evidence_sft/v3/ (형태 정답층 규칙, 8,000자)
python scripts/build_task3_evidence.py                    # 과제 3: data/task3/ner-written-v1/evidence/v2/ (4,000자)
python scripts/analysis/build_random_evidence.py          # 무작위 조항 조건(표 10): 각 제시 조항 폴더의 variants/rand/
)
```

### 2. 로컬 모델

```bash
( set -e
M=gemma4_12b   # 또는 qwen38_27b
# Vanilla (과제 1·2)
python scripts/run_task1_vanilla_v2.py --gpu 0 --models $M
python scripts/run_task2_vanilla.py --gpu 0 --models $M
# SFT와 SFT+RAG (과제 1·2): 학습 후 test 평가. 평가는 sft(조항 없음)와 sft_rag(고정한 제시 조항)를 함께 돈다.
for T in 1 2; do E=$([ $T = 1 ] && echo v4 || echo v3)
  python scripts/train_evidence_sft.py --task $T --gpu 0 --evidence $E --epochs 3 --baseline --model $M --stage train
  python scripts/train_evidence_sft.py --task $T --gpu 0 --evidence $E --epochs 3 --baseline --model $M --split test --stage eval
  python scripts/train_evidence_sft.py --task $T --gpu 0 --evidence $E --epochs 3 --baseline --model $M --split test --stage score
done
# Vanilla+RAG (과제 1·2): SFT+RAG 로그의 제시 조항 해시와 문항마다 대조한 뒤 실행
python scripts/run_vanilla_rag_frozen.py --gpu 0 --tasks 1 2 --models $M --stage run
python scripts/run_vanilla_rag_frozen.py --tasks 1 2 --models $M --stage score
# RAFT와 RAFT+RAG (과제 1·2): 위 학습 명령에서 --baseline을 뺀다.
# 과제 3: 여섯 조건(vanilla, vanilla_rag, sft, sft_rag, raft, raft_rag)
python scripts/run_task3.py --stage train --model $M --adapter sft --gpu 0
python scripts/run_task3.py --stage train --model $M --adapter raft --gpu 0
python scripts/run_task3.py --stage eval --model $M --gpu 0 --split test
python scripts/run_task3.py --stage export --model $M --split test
)
```

변형 조건은 같은 명령에 인자나 환경변수를 더한다(주지 않으면 기본 실행과 같다).

| 조건 | 과제 1·2 (`train_evidence_sft.py`, `run_vanilla_rag_frozen.py`) | 과제 3 (`run_task3.py`) |
|---|---|---|
| 학습 시드 23·24 | `--seed 23` | `TASK3_SEED=23` |
| 학습 1,000·5,000문장 | `--train-rows 1000` | `TASK3_TRAIN_ROWS=1000` |
| 무작위 조항 | SFT: `--evidence-variant rand --stage eval`, Vanilla: `VRAG_EVIDENCE_VARIANT=rand` | `TASK3_EVIDENCE_VARIANT=rand --conditions vanilla_rag sft_rag` |

### 3. 프론티어 모델 (OpenAI Batch API)

`--model`, `--condition`, `--repeat`은 `=`로 붙여 쓴다(`--model=astra`). 띄어 쓰면 스크립트가 멈춘다.

- 실험 때 GPT-5.6 Sol의 과제 1 RAG는 두 번 돌았다. 처음 배치(`test`, 2026-10-11)의 과제 1 RAG는 이전 판 제시 조항(문항당 2,400자)이어서, 과제 1 RAG만 v4 제시 조항으로 다시 돌렸다(`--variant=t1v4`, `test_t1v4`, 10-13). 표의 과제 1 Sol RAG는 `test_t1v4`, 나머지 Sol 칸은 `test`의 값이다. 공개본은 이 두 배치를 하나로 합쳐 처음부터 v4 제시 조항으로 요청을 만든다(`--variant` 없음, 결과는 `test`). 요청 내용은 실험 때의 두 배치와 같다(Sol은 JSON 키 순서만 다르고 내용이 같았다). 집계 스크립트는 `test_t1v4`가 있으면 그것을, 없으면 `test`를 읽는다.
- `build`는 폴더에 `requests.jsonl`이 이미 있으면 지금 코드로 만든 요청과 바이트까지 같을 때만 그대로 쓰고, 다르면 멈춘다. 새 실행은 새 폴더에서 한다.

```bash
( set -e
for S in build split drive collect score; do python scripts/frontier_batch.py --stage $S; done                # 과제 1·2, GPT-5.6 Sol
for S in build split drive collect score; do python scripts/frontier_batch.py --stage $S --model=astra; done  # GPT-6 Astra (--repeat=2, --repeat=3 반복)
for C in vanilla vanilla_rag; do for S in build split drive collect score; do
  python scripts/task3_frontier_batch.py --stage $S --condition=$C; done; done                               # 과제 3 (--model=astra 동일)
python scripts/export_frontier_results.py
python scripts/export_frontier_results.py --model=astra
)
```

### 4. 집계와 검정 (GPU 불필요)

```bash
( set -e
python scripts/make_final_comparison.py
python scripts/make_task3_comparison.py
python scripts/make_format_failure_breakdown.py
python scripts/rescore_format_v2.py           # 논문의 형식 실패 기준(format_v2)으로 재채점
python scripts/analysis/reanalysis.py         # Holm 보정, 문서 단위 군집 부트스트랩, 표 17, 입력 길이(표 A3)
python scripts/analysis/new_results.py        # 추가 실행(시드, 무작위 조항, 소규모 학습, Astra 반복) 채점
python scripts/analysis/seed_mean.py          # 표 8, 표 A1, 표 A4: SFT 세 시드 평균
python scripts/analysis/raft_table.py         # 표 11
(cd scripts/analysis && python cluster_extra.py && python kiwi_seedmean.py)   # 표 10·A5, 표 12·A6, 표 9
)
```

- 출력은 `results/`와 `runs/additional/`에 쓴다. Vanilla와 Vanilla+RAG의 실행 로그는 실행 날짜 폴더(`runs/task1/2026-09-28/…`, `runs/task1/2026-10-26/…`)에 쌓이고 엔진의 `RUN_DATE`가 이 이름을 정한다. 집계 스크립트는 같은 경로를 읽는다.
- Kiwi 기준선: `PYTHONPATH=.kiwi-0.23.2:src python scripts/analysis/kiwi_baseline.py --stage analyze` 후 `PYTHONPATH=src python scripts/analysis/kiwi_baseline.py --stage score`.
- 판정 조항 투입(4.2 각주, 5.2): `scripts/analysis/judged_clause.py --task {1,2,3} --stage build|run|score` (Gemma 4 12B SFT, 시드 22).

### 논문 표와 스크립트

| 논문 | 스크립트(비교 묶음 이름) |
|---|---|
| 표 4 (과제별 자료 규모), 태그 빈도 | `lists/build_tag_stats.py`, `scripts/analysis/reanalysis.py` (descriptives) |
| 표 8, 표 A1, 표 A4 | `seed_mean.py` (`표8`, `표A1`) |
| 표 9 | `kiwi_baseline.py`, `kiwi_seedmean.py` |
| 표 10, 표 A5 | `new_results.py`, `cluster_extra.py` (`표10`) |
| 표 11 | `raft_table.py` |
| 표 12, 표 A6 | `new_results.py`, `cluster_extra.py` (`표12 n1000`, `표12 n5000`) |
| 표 17 | `reanalysis.py` (`표17`) |
| 표 A2 (형식 실패 유형) | `rescore_format_v2.py` |
| 표 A3 (입력 길이) | `reanalysis.py` (`prompt_lengths.csv`) |

## 설정

- 시드: 데이터 분할 22, 학습 22·23·24(10,000문장 SFT), 22(RAFT, 소규모 SFT), 소규모 학습 문장 추출 20261115(고정 순열, 1,000 ⊂ 5,000 ⊂ 10,000), RAFT 학습용 조항 섞기 20261009(과제 1·2)·20261020(과제 3), 무작위 조항 20261116~20261118(과제별), 부트스트랩은 스크립트별 고정값(2,000회).
- 학습: QLoRA r 16, α 16, dropout 0, 학습률 5e-5, 배치 1 × 누적 4, 3 epoch, 학습 최대 길이 6,144토큰. 학습 시퀀스는 추론 프롬프트 토큰 + 정답 토큰이며 모든 행을 학습 전에 검증한다(`sft_tokenize.py`, `train_evidence_sft.py`의 `pretokenize`). 실행별 값은 `configs/training.json`.
- 추론: greedy, 표에는 첫 출력만 쓴다(위 「실행 순서」), 최대 생성 768토큰(과제 3은 1,536). 추론 최대 길이(프롬프트 + 생성)는 과제 1·2의 SFT·RAFT 계열과 Vanilla+RAG가 6,912토큰, Vanilla가 2,560토큰(과제 1)·2,048토큰(과제 2), 과제 3은 모든 조건 7,680토큰이다. 실행 전에 모든 프롬프트가 이 길이 안에 드는지 확인하고 넘으면 중단한다(`audit_lengths`). 값은 `configs/inference.json`.
- 모델: Gemma 4 12B `unsloth/gemma-4-12b-it` 55cdba0740a9765956f49501f689a66b098feda3(불러올 때 bitsandbytes 4비트 양자화), Qwen 3.8 27B `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` 8aa5f05d26b7205477066e1449e0af13f762a299. 두 모델 모두 추론 모드를 끈다(Qwen `enable_thinking=False`).
- 프론티어: OpenAI Batch API. `gpt-5.6-sol`(사고 강도 none, temperature 0, 출력 상한 768토큰·개체명 1,536토큰), `gpt-6-astra`(사고 강도 low, temperature 미지정, 출력 상한 8,192토큰). 응답에 기록된 모델명은 요청 모델명과 같다. 응답 일자: GPT-5.6 Sol 2026-10-11(과제 1 Vanilla, 과제 2)·10-13(과제 1 Vanilla+RAG)·10-21(과제 3), GPT-6 Astra 2026-10-25(1회차)·11-15(2·3회차). 조건별 값은 `configs/frontier.json`.

## 표본 자료로 동작 확인

말뭉치·모델·GPU 없이, 자료 준비부터 채점까지 코드가 이어져 돌아가는지 확인한다(모델 성능은 보지 않는다). 몇 초 걸리며, 임시 폴더에 복사해서 돌리므로 저장소를 바꾸지 않는다.

1. **가상 말뭉치**: 문장 틀 두 개("민수가 도서관에서 책 N권을 읽었다.", "민수가 읽은 책은 N권이다.")에서 숫자만 바꾼 100문장에 형태·구문·개체명 정답을 붙여 국립국어원 JSON 형식으로 쓰고, 가상 지침 파일도 만든다(`sample_data/make_sample.py`). 데이터 준비가 같은 문장을 하나로 합치므로 숫자를 바꾼다.
2. **데이터 준비**: 실험과 같은 분할 스크립트로 학습 80 · 검증 10 · 평가 10문장을 만든다(규모만 `ANNOTATION_SPLIT_LIMITS`로 줄임).
3. **조항 선별**: 과제 2의 조항 활성화 규칙으로 가상 지침에서 문장마다 제시할 조항을 골라 파일로 고정한다.
4. **프롬프트·채점 확인**(`scripts/smoke_check.py`): 과제마다 평가 문장의 프롬프트를 만들어 보여 주고,
   - 정답 주석을 모델 답인 것처럼 넣어 100%가 나오는지(출력 해석과 채점이 서로 맞는지),
   - 끝을 자른 답을 넣어 형식 실패로 처리되는지 본다.

모두 통과하면 `smoke check passed`가 나온다. 실제 모델 생성과 학습까지 돌려 보려면 아래 노트북을 쓴다.

```bash
( set -e
pip install -e . ijson
bash scripts/smoke_test.sh
)
```

### 전체 과정 체험 노트북 (GPU)

`notebook/annotation_pipeline_demo.ipynb`는 같은 가상 표본으로 형태 분석의 전체 과정(분할 → 조항 선별·고정 → Vanilla, Vanilla+RAG → SFT 학습 → SFT, SFT+RAG → 채점)을 Gemma 4 12B로 돌린다. 노트북은 함수를 새로 쓰지 않고 저장소 모듈과 스크립트를 부르며, 규모만 학습 80 · 검증 10 · 평가 10문장으로 줄인다. 가상 지침 파일은 대응표의 조항 번호·제목에 가상 본문을 붙인 것이므로 수치는 논문 결과와 무관하다.

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GPU 1장, VRAM 24GB 이상 권장(RTX 5090에서 nvidia-smi로 잰 최대 사용량 약 11.9GB, SFT 학습 때), CUDA 12.8 |
| 시간 | RTX 5090에서 약 9분(모델이 캐시에 있을 때, SFT 학습 약 2.5분 포함) |
| 설치 | 노트북 Cell 0-a(`requirements-host.lock`, kiwipiepy 0.23.2는 `.kiwi-0.23.2/`에 따로) |
| 모델 캐시 | `HF_HOME`(처음 실행 때 `unsloth/gemma-4-12b-it` 고정 리비전을 내려받는다) |
| 실행 위치 | `notebook/`에서 연다. 저장소를 `notebook/work/`에 복사해 그 안에서 돈다 |

## 목록 파일

### `lists/ids_{morphology,dependency,ner}.tsv` (과제별 12,500행)

| 열 | 내용 |
|---|---|
| `split` | train / dev / test |
| `item_id` | 실험의 문항 ID |
| `document_id` | 말뭉치 문서 ID |
| `sentence_ids` | 말뭉치 문장 ID. 여러 개면 `;`로 잇는다 |
| `n_sentences` | 문항을 이루는 말뭉치 문장 수 |
| `smallest_train_subset` | train만. 이 문항이 들어가는 가장 작은 학습 규모(1000 / 5000 / 10000) |

### `lists/clauses_{morphology,dependency,ner}.tsv` (과제별 13,750행)

| 열 | 내용 |
|---|---|
| `split` | train / dev / test |
| `condition` | `selected` = 실제 선별 조항(Vanilla+RAG, SFT+RAG, RAFT+RAG, RAFT 학습 입력). `random` = 무작위 조항 조건(test만) |
| `item_id` | `ids_*.tsv`와 같은 ID |
| `mode` | `own`(그 문항에 선별된 조항), `distractor`(다른 문항의 조항), `none`(조항 없음), `random`. train의 distractor·none은 RAFT 학습 입력의 구성이다 |
| `units` | 개체명만. 선별 단위 번호(무작위 조건은 무작위로 뽑은 단위 번호) |
| `sections` | 프롬프트에 실제로 넣은 조항 번호(제시 순서). 제시한 지침 글의 조항 머리(`[번호] 제목`)에서 뽑았다. 과제 2는 선별 순서가 아니라 지침 문서 순서로 제시했다. 형태 분석과 개체명은 조항 아래의 하위 조항도 함께 들어간다(형태 분석은 조항 블록 안의 `  [번호] 제목` 줄) |
| `evidence_chars` | 넣은 지침 글의 글자 수 |
| `evidence_sha256` | 넣은 지침 글의 SHA-256. 다시 만든 제시 조항이 실험 때와 같은지 대조하는 데 쓴다 |

### `lists/tags_{morphology,dependency,ner}.tsv`

`tag`(형태 품사, 구문 관계, 개체명 태그)와 분할별 정답 출현 수(`train`, `dev`, `test`; 형태는 형태소, 구문은 어절, 개체명은 개체 단위).

### `lists/judged_clause/`

판정 조항 투입 실험의 대상(두 판정자가 모두 유형 ①로 보고 적용 조항에 합의한 오답 31건. 조항 없이 다시 추론해도 맞게 나온 2건을 빼면 논문 각주의 29건이다). `targets.csv`는 문항 ID, 오답 위치(어절 번호), 오답 유형, 합의 조항 번호(한 판정자 열에 채움)만 담는다. `ner_spans.json`은 개체명 대상의 정답·SFT 예측 개체 위치(글자 오프셋)와 태그다.

## 라이선스

코드는 MIT 라이선스(`LICENSE`)를 따른다. 말뭉치와 지침 보고서의 권리와 이용 조건은 국립국어원의 것을 따른다.
