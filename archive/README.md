# InSight — 서울 상권 매출 취약성 탐지

서울시 상권분석서비스 공개데이터로,
사람이 표 하나만 보고는 못 알아채는 **조건부 상호작용**(업종 x 경쟁밀도, 상권유형 x 업종 등)이
실제 매출에 얼마나 영향을 주는지 예측 → 발굴 → 증명의 3단계로 찾아내고,
Streamlit 대시보드로 눈으로 확인할 수 있게 만들었다.
데이터 파이프라인부터 모델링·발굴·검증·대시보드까지 설계·구현한 개인 프로젝트.

기획 배경은 `InSight_기획서.docx` 참고.
프로젝트 진행 중 내린 모든 결정과 그 이유, 실행 결과는 `decisions.md`에 시간순으로 기록되어 있다.
README는 전체 그림을 빠르게 보기 위한 요약이다.

## 핵심 결과

| 단계                 | 결과                                                                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Layer 1 (예측)       | XGBoost, holdout(2026 Q1, 완전히 미래 분기) R²(log)=0.923, 기준선(상권x업종 과거평균) 대비 MAE**+11.0%** 개선                             |
| Layer 2 (발굴)       | 76개 피처 전수조합 2,850쌍 → SHAP Top-15 → H-statistic 교차검증 6쌍 → 교란통제 생존**4쌍**                                              |
| Layer 3 (증명·방어) | 상호작용 모델이 주효과 전용(depth=1) 모델보다 MAE**34.6%** 개선 / 상권·계절성 통제 후에도 잔차의 **R²=0.729**가 조건 피처로 설명됨 |
| 3-way 확장           | 업종 x 경쟁점포수 x 상권구분 조합이 관광특구에서 유의하게 강해짐(로컬 H=0.127) — 소표본이지만 매칭 재검증으로 확인                              |

확정된 헤드라인 발견 4개:

1. 업종 x 프랜차이즈 점포수
2. 상권구분 x 프랜차이즈 점포수
3. 업종 x 동일업종 경쟁점포수
4. 상권구분 x 업종

("동일업종 경쟁점포수 x 순증감률"은 교란통제 후 H-statistic이 0.079→0.021로 꺼져서
제외 — `decisions.md`의 Layer 3 항목 참고.)

## 데이터

서울 열린데이터광장 상권분석서비스 오픈API(`openapi.seoul.go.kr`), 상권×업종×분기
단위 5개 테이블을 수집해 조인했다.

| 테이블 | 서비스ID         | 내용                          | 단위             | 행 수     |
| ------ | ---------------- | ----------------------------- | ---------------- | --------- |
| selng  | VwsmTrdarSelngQq | 추정매출                      | 상권×업종×분기 | 460,329   |
| stor   | VwsmTrdarStorQq  | 점포(경쟁·개폐업)            | 상권×업종×분기 | 1,604,844 |
| flpop  | VwsmTrdarFlpopQq | 생활인구(유동인구)            | 상권×분기       | 34,633    |
| fclty  | VwsmTrdarFcltyQq | 집객시설                      | 상권×분기       | 33,138    |
| relm   | TbgisTrdarRelm   | 영역-상권(자치구/행정동/좌표) | 상권(정적)       | 1,650     |

임차료 데이터는 아직 확보하지 못했다(필요해지는 시점에 별도 정찰 예정) — `decisions.md`
참고.

## 파이프라인

```
수집 → 패널 조인 → EDA → 전처리 → 피처 엔지니어링
  → Layer 1 예측(XGBoost) → Layer 2 발굴(SHAP+H-stat) → Layer 3 증명·방어
  → 대시보드 사전계산 → Streamlit 대시보드
```

| 단계                 | 스크립트                                 | 산출물                                                                                       |
| -------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------- |
| 수집                 | `scripts/collect_seoul_data.py`        | `data/raw/*.csv`                                                                           |
| 패널 조인            | `scripts/build_panel.py`               | `data/panel.parquet`                                                                       |
| EDA                  | `scripts/eda.py`                       | `data/eda_report/*.csv`                                                                    |
| 전처리               | `scripts/prep_model_data.py`           | `data/panel_model.parquet`                                                                 |
| 피처 엔지니어링      | `scripts/feature_engineering.py`       | `data/panel_features.parquet`                                                              |
| Layer 1 예측         | `scripts/train_model.py`               | `models/xgb_v1.joblib`, `data/predictions_holdout.csv`                                   |
| Layer 2 발굴 (2-way) | `scripts/discover_interactions.py`     | `data/interactions/*.csv`                                                                  |
| Layer 2 발굴 (3-way) | `scripts/discover_3way.py`             | `data/interactions/3way_candidates.csv`                                                    |
| Layer 3 증명·방어   | `scripts/layer3_validate.py`           | `models/xgb_main_effect_only.joblib` 등, `data/interactions/layer3_confound_control.csv` |
| 대시보드 사전계산    | `scripts/precompute_dashboard_data.py` | `data/dashboard/*.csv`                                                                     |
| 대시보드             | `dashboard/app.py`                     | Streamlit 앱                                                                                 |

각 단계는 이전 단계 산출물(parquet/joblib)을 그대로 읽으므로, 순서대로 실행하면
이어진다. 이미 산출물이 저장소에 포함되어 있어 대시보드만 보고 싶다면 아래 "빠르게
대시보드만 보기"로 건너뛰어도 된다.

## 시작하기

### 0. 환경 준비

```bash
pip install -r requirements.txt
```

Python 3.12 기준. 서울 열린데이터광장 API 키가 필요하면 프로젝트 루트에 `.env` 파일을
만들고 다음을 채운다(수집 단계에서만 필요, 이미 받은 데이터로 대시보드만 보는 경우엔
불필요):

```
SEOUL_OPENAPI_KEY=발급받은키
```

### 1. 전체 파이프라인 처음부터 재현하기

```bash
python scripts/collect_seoul_data.py        # 전체 수집 (--table <alias>로 개별 실행 가능)
python scripts/build_panel.py
python scripts/eda.py
python scripts/prep_model_data.py
python scripts/feature_engineering.py
python scripts/train_model.py
python scripts/discover_interactions.py
python scripts/discover_3way.py
python scripts/layer3_validate.py
python scripts/precompute_dashboard_data.py
```

### 2. 빠르게 대시보드만 보기

저장소에 이미 모든 중간 산출물(`data/`, `models/`)이 포함되어 있으면 파이프라인을 다시
돌릴 필요 없이 바로 대시보드를 띄울 수 있다.

```bash
streamlit run dashboard/app.py
```

브라우저에서 `http://localhost:8501` 이 자동으로 열린다. 6개 탭 구성:

- **개요** — 핵심 KPI, 파이프라인 흐름, 헤드라인 발견, 알려진 한계
- **직관 vs AI (Layer 1)** — 기준선/주효과전용/정식모델 성능 비교, 자치구·업종 필터로
  실제매출 vs 예측매출 탐색
- **숨은 상호작용 (Layer 2)** — 발굴 퍼널, 후보 랭킹, 확정 4쌍의 partial dependence
  히트맵
- **3중 상호작용** — 상권구분별 로컬 H-statistic (관광특구 소표본 케이스 포함)
- **증명·방어 (Layer 3)** — 대조군 검증, 교란통제 전/후 R²·H-statistic 비교
- **상권 지도** — 실제 좌표(EPSG:5181→WGS84 변환) 위에 매출/경쟁강도/클러스터 표시

데이터가 갱신되면 대시보드를 새로고침하기 전에 `python scripts/precompute_dashboard_data.py`를
다시 돌려야 한다(대시보드 자체는 무거운 재계산을 하지 않고 `data/dashboard/*.csv`만
읽는다).

## 리포트 (Artifact)

파이프라인 전체를 정리한 리포트 두 편을 별도로 publish해뒀다.

- [InSight 데이터 정찰 리포트](https://claude.ai/code/artifact/f0f86466-2a46-4e28-9586-59a1ad744578) — 5개 API 테이블 구조·기초통계
- [InSight 파이프라인 리포트](https://claude.ai/code/artifact/503e7140-d68e-4efb-aea6-a618f219febd) — Layer 1~3 전체 결과 요약

## 저장소 구조

```
상권분석/
├── InSight_기획서.docx        기획 원문 (업종 소분류 "247종" 표기는 정정 필요 — 실제 63종)
├── decisions.md                의사결정/실행 기록 원본 (가장 자세한 문서)
├── requirements.txt
├── .env                        SEOUL_OPENAPI_KEY (커밋 금지)
├── .streamlit/config.toml      대시보드 테마
├── scripts/                    파이프라인 각 단계 스크립트
├── dashboard/                  Streamlit 대시보드 (app.py, theme.py, data_loader.py)
├── data/
│   ├── raw/                    API 원본 수집 CSV
│   ├── checkpoints/            수집 재시작용 체크포인트
│   ├── eda_report/             EDA 결과
│   ├── interactions/           Layer 2/3 발굴·검증 결과
│   ├── dashboard/               대시보드 사전계산 CSV
│   ├── panel*.parquet          단계별 조인/전처리/피처 패널
│   └── predictions_holdout.csv Layer 1 holdout 예측
└── models/                     학습된 모델(joblib)
```

## 알려진 한계

- 임차료(rent) 데이터 미확보 — 필요해지는 시점에 별도 정찰 예정
- 전국 확장(data.go.kr 소상공인시장진흥공단 API)은 임차료 정보가 없어 서울 PoC 완료
  이후로 미룸
- 관광특구는 발굴기간 기준 표본이 다른 상권구분보다 작음 — 매칭 표본 재검증으로 결과
  자체는 유지되나 일반화에는 주의 필요
- 4-way 이상 상호작용은 탐색 범위 밖으로 명시적으로 제외
- 기획서 원문의 "업종 소분류 247종" 표기는 실제 63종으로 정정 필요(원문 미수정, 여기와
  `decisions.md`에만 반영)
