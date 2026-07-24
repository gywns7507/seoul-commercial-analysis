# InSight — 상권 매출 진단 및 창업 가이드

**🔗 라이브 데모: [seoul-commercial-analysis-5fsljhseuxkwbrkhjahpda.streamlit.app](https://seoul-commercial-analysis-5fsljhseuxkwbrkhjahpda.streamlit.app/)**

서울시 상권분석서비스 데이터를 분석해 **매출 상위·하위 상권을 가르는 요인을 AI로 검증**하고,
이를 바탕으로 **성장 가능성 있는 상권을 예측**해 예비 창업자에게 실질적인 가이드를 제공하는
프로젝트입니다.

핵심 질문: *"서울시 상권 중 매출 상위·하위 지역을 가르는 진짜 요인은 무엇이며, 그 요인들을
알면 지금은 저평가되어 있지만 앞으로 성장할 상권을 미리 찾아낼 수 있을까?"*

전체 기획 의도는 [new_상권분석_기획서.md](new_상권분석_기획서.md), 진행 중 내린 모든
결정과 그 이유·검증 결과는 [decisions.md](decisions.md)에 시간순으로 기록되어 있습니다.
**"왜 이렇게 만들었는지"가 궁금하면 decisions.md를 먼저 찾아보세요.**

---

## 1. 30초 요약: 무엇을 볼 수 있는가

| 하고 싶은 것                                             | 볼 파일                                                              |
| -------------------------------------------------------- | -------------------------------------------------------------------- |
| 결과를 바로 눈으로 보고 싶다                             | 아래[2. 대시보드 실행](#2-대시보드-실행)                              |
| 이 프로젝트가 무슨 근거로 이런 결론을 냈는지 궁금하다    | [decisions.md](decisions.md) (시간순 기록, 실패한 시도와 이유도 포함) |
| 원래 기획 의도·8단계 설계를 보고 싶다                   | [new_상권분석_기획서.md](new_상권분석_기획서.md)                      |
| 특정 컬럼(예:`SATURATION_PCTL`)이 뭘 뜻하는지 궁금하다 | [data/data_dictionary.csv](data/data_dictionary.csv)                  |
| 분석을 처음부터 다시 재현하고 싶다                       | 아래[4. 파이프라인 재현](#4-파이프라인-재현-스크립트-실행-순서)       |

---

## 2. 대시보드 실행

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

브라우저에서 `localhost:8501`이 열립니다. 왼쪽 사이드바에서 **업종**(62개 선택지: 61개
업종 + "전체")과 **자치구**(다중선택, 선택 안 하면 전체)를 고르면 아래 7개 탭이 전부
그 조건 기준으로 갱신됩니다.

> 대시보드는 CSV를 읽기만 할 뿐 아무것도 재계산하지 않습니다. 데이터를 갱신하려면
> [4. 파이프라인 재현](#4-파이프라인-재현-스크립트-실행-순서)의 스크립트를 다시 실행하세요.

### Streamlit Community Cloud 배포

**배포된 대시보드: https://seoul-commercial-analysis-5fsljhseuxkwbrkhjahpda.streamlit.app/**

이 리포는 그대로 [share.streamlit.io](https://share.streamlit.io)에 연결해 배포할 수 있습니다
(메인 파일: `dashboard/app.py`). `data/raw/`·`panel.parquet`·`panel_model.parquet`·
`panel_features.parquet`(합쳐서 약 800MB, GitHub 100MB 파일 한도를 넘음)는 git에
포함하지 않고, 대시보드가 실제로 읽는 컬럼만 추린 `panel_features_dashboard.parquet`
(23MB)만 커밋합니다 — Git LFS 없이도 일반 git으로 충분합니다. 파이프라인을 처음부터
재현할 게 아니라면 이 배포용 파일만으로 대시보드가 완전히 동작합니다.

### 탭별 안내

| # | 탭                                   | 보여주는 것                                                                                                                                                                                                                                                                                  |
| - | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 | **개요**                       | 대시보드 사용법, 분기별 매출·점포수 추이, 자치구 선택 시 그 지역에서 잘 되는 업종 Top15 / 업종 선택 시 그 업종이 잘 되는 자치구 Top15(집계 기간 임의 선택 가능)                                                                                                                             |
| 2 | **Top10/Bottom10 & 요인**      | 맨 위에 **AI 모델(Layer1 XGBoost) 기준 SHAP 요인 중요도** — 선택한 업종·자치구 데이터 전체에서 모델이 실제로 어떤 요인에 얼마나 의존했는지 상위 8개를 막대+표로 표시(극단값 대조가 아니라 분포 전체 기준이라 아래와 순서가 다를 수 있음). 그 아래 선택한 업종(또는 전체)의 매출 상위·하위 상권과, 그 차이를 만드는 특성(유동인구·경쟁강도·시설밀도 등) 대조.**기준분기를 최신분기/과거 특정분기/전체기간(21개 분기 평균) 중 고를 수 있고**, 자치구를 고르면 전국 랭킹이 아니라 **그 조건 안에서 다시 순위**를 매김              |
| 3 | **생존·폐업 위험**            | 매출 수준과 별개로, 업종 내 상대적 폐업위험이 높은/낮은 상권을 매출×위험 2x2 사분면으로 구분                                                                                                                                                                                                |
| 4 | **업종 포화도(레드/블루오션)** | 업종별 공급밀도(유동인구 대비 점포수)로 과포화(레드오션)/저포화+수요확인(블루오션 후보) 판별                                                                                                                                                                                                 |
| 5 | **유사 상권 벤치마킹**         | 특정 업종에서, 관심 상권과 조건(매출과 무관한 특성)이 비슷하면서 이미 매출 상위 30%인 "성공 사례" 매칭                                                                                                                                                                                       |
| 6 | **성장 가능성 추천**           | 다음 분기 매출 증가율을 예측하는 모델.**기준분기 선택**에 따라 화면이 3가지로 갈림 — 최신분기(진짜 예측, 정답 없음) / 검증구간(VAL·HOLDOUT, 모델이 안 본 데이터라 정확도의 진짜 근거) / 학습구간(TRAIN, 이미 본 데이터라 "참고용" 경고 표시). 저평가·성장유망 상권 후보도 함께 제시 |
| 7 | **창업 가이드 요약**           | 위 5개 산출물을 한 상권 기준으로 합쳐 "생존위험 낮음 + 레드오션 아님"인 곳에 ★우선추천 표시, 상권을 고르면 벤치마킹 대상까지 함께 제시. 맨 아래 접힌 "방법론" expander에 Layer2/3 헤드라인 발견 4쌍 + 업종횡단 공통요인(근거자료) 포함                                                     |

컬럼명은 전부 [data/data_dictionary.csv](data/data_dictionary.csv) 기준으로 한글
라벨링되어 있습니다(예: `TOT_FLPOP_CO` → "유동인구(총량)"). 라벨이 궁금한 컬럼이
영어 코드 그대로 보인다면 정의서에 아직 없는 컬럼이라는 뜻이니, 그 CSV에 한 줄
추가하면 대시보드 전체에 반영됩니다.

---

## 3. 프로젝트 구조

```
상권분석/
├── new_상권분석_기획서.md      # 원본 기획 문서 (8단계 설계)
├── decisions.md                # 의사결정 기록 — 무엇을 왜 그렇게 했는지 전부 시간순 기록
├── requirements.txt
├── .env                        # SEOUL_OPENAPI_KEY (커밋 금지)
├── .gitignore                  # .env·대용량 파이프라인 산출물·캐시 제외 (§2 참고)
│
├── scripts/                    # 데이터 수집부터 분석까지 파이프라인 (실행 순서는 §4 참고)
│   ├── collect_seoul_data.py       # 서울 열린데이터광장 API 수집
│   ├── build_panel.py              # 원본 5개 테이블 조인 -> panel.parquet
│   ├── eda.py                      # 결측치·이상치·왜도 EDA
│   ├── prep_model_data.py          # 모델링 전처리 -> panel_model.parquet
│   ├── feature_engineering.py      # 파생피처 + 상권 클러스터링 -> panel_features.parquet
│   ├── train_model.py              # Layer1: 매출 '수준' 예측(XGBoost)
│   ├── discover_interactions.py    # Layer2: SHAP Interaction 발굴(2-way)
│   ├── discover_3way.py            # Layer2: 3-way 확장 탐색
│   ├── layer3_validate.py          # Layer3: 발견 검증(주효과 대조·교란통제)
│   ├── rank_top_bottom.py          # Top10/Bottom10 도출 + 공통요인탐색
│   ├── survival_risk_analysis.py   # 생존·폐업 위험 분석
│   ├── saturation_analysis.py      # 업종 포화도(레드/블루오션)
│   ├── similarity_matching.py      # 상권 유사도 벤치마킹 매칭
│   ├── train_growth_model.py       # 성장 가능성 예측(XGBoost, 타겟=매출 증가율)
│   ├── compute_shap_importance.py  # (업종,자치구)별 SHAP 요인 중요도(Tab2 최상단)
│   ├── data_dictionary.py          # 컬럼 라벨 로더 (스크립트·대시보드 공용)
│   ├── build_dashboard_panel.py    # panel_features.parquet -> 배포용 경량판(panel_features_dashboard.parquet)
│   └── precompute_dashboard_data.py  # 구버전 대시보드용 — 현재 대시보드는 미사용
│
├── dashboard/                  # 창업 가이드 Streamlit 대시보드
│   ├── app.py                      # 메인 앱 (7개 탭)
│   ├── data_loader.py              # CSV 캐시 로더
│   └── theme.py                    # 색상·레이아웃 공통 테마
│
├── data/
│   ├── raw/                        # 원본 수집 CSV (selng·stor·flpop·fclty·relm) — git 미포함(§4로 재현)
│   ├── panel.parquet               # 원본 조인 결과 (460,329행 x 111컬럼) — git 미포함(§4로 재현)
│   ├── panel_model.parquet         # 전처리 완료(모델링용) — git 미포함(§4로 재현)
│   ├── panel_features.parquet      # 파생피처 + 클러스터 포함, 147컬럼 202MB — **대부분의 분석이 이걸 기준으로 함** — git 미포함(§4로 재현)
│   ├── panel_features_dashboard.parquet  # 위 파일 중 대시보드가 쓰는 33컬럼만 추린 배포용 경량판(23MB, git 포함)
│   ├── data_dictionary.csv         # 테이블 정의서: 컬럼코드 -> 한글라벨 (73개)
│   ├── data_dictionary_values.csv  # 코드값 -> 한글라벨 (예: 상권클러스터 0/1/2)
│   ├── eda_report/                 # EDA 산출물
│   ├── interactions/                # Layer2/3 산출물(SHAP·H-stat·교란통제·3-way)
│   ├── rankings/                    # Top10/Bottom10 + 요인대조
│   ├── importance/                  # (업종,자치구)별 SHAP 요인 중요도
│   ├── survival/                    # 생존·폐업 위험 셀별 결과
│   ├── saturation/                  # 업종 포화도 셀별 결과
│   ├── similarity/                  # 유사상권 벤치마킹 매칭 결과
│   ├── growth/                      # 성장가능성 예측 결과
│   └── predictions_holdout.csv     # Layer1 hold-out(2026Q1) 예측 vs 실제
│
├── models/                     # 학습된 모델(joblib) — xgb_v1, xgb_growth_v1 등
└── archive/                    # 이전 기획서(InSight_기획서.docx) 등 과거 문서 보관
```

---

## 4. 파이프라인 재현 (스크립트 실행 순서)

기획서의 8단계와 스크립트·산출물 대응표입니다. 순서대로 실행하면 전체가 재현됩니다.

| 단계   | 기획서 내용                        | 스크립트                                                                                                | 산출물                                                 |
| ------ | ---------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| 0      | 데이터 수집·조인·전처리          | `collect_seoul_data.py` → `build_panel.py` → `prep_model_data.py` → `feature_engineering.py` | `panel_features.parquet`                             |
| Layer1 | 매출 수준 예측(기반 모델)          | `train_model.py`                                                                                      | `models/xgb_v1.joblib`                               |
| Layer2 | SHAP Interaction 요인 발굴         | `discover_interactions.py`, `discover_3way.py`                                                      | `data/interactions/*.csv`                            |
| Layer3 | 발견 검증(주효과 대조·교란통제)   | `layer3_validate.py`                                                                                  | `data/interactions/layer3_confound_control.csv`      |
| 1~2    | Top10/Bottom10 도출 + 공통요인탐색 | `rank_top_bottom.py`                                                                                  | `data/rankings/*.csv`                                |
| -      | (업종,자치구)별 SHAP 요인 중요도   | `compute_shap_importance.py`                                                                          | `data/importance/*.csv`                              |
| 4      | 생존·폐업 위험 분석               | `survival_risk_analysis.py`                                                                           | `data/survival/*.csv`                                |
| 5      | 업종 포화도(레드/블루오션)         | `saturation_analysis.py`                                                                              | `data/saturation/*.csv`                              |
| 6      | 상권 유사도 벤치마킹 매칭          | `similarity_matching.py`                                                                              | `data/similarity/*.csv`                              |
| 7      | 성장 가능성 예측                   | `train_growth_model.py`                                                                               | `models/xgb_growth_v1.joblib`, `data/growth/*.csv` |
| -      | 대시보드 배포용 경량 패널 생성      | `build_dashboard_panel.py`                                                                            | `data/panel_features_dashboard.parquet`             |
| 8      | 창업 가이드 대시보드               | `dashboard/app.py`                                                                                    | (위 산출물을 전부 읽어 표시)                           |

```bash
# 전체 재현 (이미 data/raw/*.csv가 있다면 0단계는 생략 가능)
python scripts/build_panel.py
python scripts/prep_model_data.py
python scripts/feature_engineering.py
python scripts/train_model.py
python scripts/discover_interactions.py
python scripts/discover_3way.py
python scripts/layer3_validate.py
python scripts/rank_top_bottom.py
python scripts/compute_shap_importance.py
python scripts/survival_risk_analysis.py
python scripts/saturation_analysis.py
python scripts/similarity_matching.py
python scripts/train_growth_model.py
python scripts/build_dashboard_panel.py
streamlit run dashboard/app.py
```

> `panel_features_dashboard.parquet`은 git에 이미 포함돼 있으므로, 그냥 대시보드만
> 보고 싶다면(재현 전체를 돌릴 필요 없이) `pip install -r requirements.txt` 후
> 바로 `streamlit run dashboard/app.py`만 실행하면 됩니다. `build_dashboard_panel.py`는
> `panel_features.parquet`을 직접 갱신했을 때만 다시 실행하면 됩니다([§2 Streamlit
> Community Cloud 배포](#2-대시보드-실행) 참고).

---

## 5. 핵심 발견 요약

자세한 수치·검증 과정은 [decisions.md](decisions.md)를 참고하세요. 여기서는 최종 결론만 요약합니다.

- **Layer1 (매출 수준 예측)**: hold-out(2026Q1, 학습에 전혀 안 쓴 진짜 미래 분기) 기준 R²(log)=0.923, 기준선(과거평균) 대비 MAE +11.0% 개선.
- **Layer2/3 (요인 검증, 헤드라인 발견 4쌍)**: 업종×경쟁강도, 상권유형×업종, 업종×프랜차이즈밀도, 상권유형×프랜차이즈밀도 — 전부 상권 고정효과·계절성을 통제한 뒤에도 유지됨(2개는 오히려 강해짐).
- **Top10/Bottom10 공통요인**: 61개 업종을 가로질러 점포수·경쟁강도·집객시설이 가장 자주(90%대) Top/Bottom을 가르는 특성으로 확인 — Layer2 발견과 독립적으로 같은 신호를 재확인.
- **성장 가능성 예측**: hold-out(2025Q4→2026Q1 실제 성장) 기준 예측-실제 순위상관 0.317(기준선은 -0.028) — 예측 성장률 십분위별 실제 성장률이 완전 단조 증가해 신호가 실재함을 확인.

---

## 6. 데이터 출처

서울시 상권분석서비스 오픈API(`openapi.seoul.go.kr`) 5개 테이블(추정매출·점포·생활인구·집객시설·상권영역),
2021Q1~2026Q1(21개 분기). 인증키는 `.env`의 `SEOUL_OPENAPI_KEY`로 관리합니다(커밋 금지).
