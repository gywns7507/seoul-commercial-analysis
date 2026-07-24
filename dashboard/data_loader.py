"""대시보드 전용 캐시 로더 (새 기획서 "창업 가이드" 프레임, 2026-07-17 재작성).

대시보드는 아래 5개 분석 스크립트가 미리 계산해 둔 CSV만 읽는다 — 무거운 계산
(랭킹 집계, XGBoost 학습, KNN 매칭)은 전부 배치로 끝내 놓고 대시보드는 필터링·
시각화만 담당한다(precompute_dashboard_data.py와 동일한 설계 원칙).

  1. scripts/rank_top_bottom.py        -> data/rankings/*.csv
  2. scripts/survival_risk_analysis.py -> data/survival/*.csv
  3. scripts/saturation_analysis.py    -> data/saturation/*.csv
  4. scripts/similarity_matching.py    -> data/similarity/*.csv
  5. scripts/train_growth_model.py     -> data/growth/*.csv

Layer 2/3(SHAP·H-statistic·교란통제)에서 이미 확정된 헤드라인 발견은
data/interactions/*.csv(기존 산출물, 재계산 없이 그대로 재사용)를 근거자료로 쓴다.

즉석 재계산(개요 탭 추이, 지역↔업종 순위, Tab2 분기선택)이 필요할 때는
data/panel_features_dashboard.parquet(scripts/build_dashboard_panel.py 산출물,
panel_features.parquet의 배포용 경량판)을 읽는다.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RANKINGS_DIR = ROOT / "data" / "rankings"
SURVIVAL_DIR = ROOT / "data" / "survival"
SATURATION_DIR = ROOT / "data" / "saturation"
SIMILARITY_DIR = ROOT / "data" / "similarity"
GROWTH_DIR = ROOT / "data" / "growth"
INTER_DIR = ROOT / "data" / "interactions"
IMPORTANCE_DIR = ROOT / "data" / "importance"
PANEL_PATH = ROOT / "data" / "panel_features_dashboard.parquet"

# Layer2/3에서 확정된 헤드라인 발견 4쌍 (decisions.md 2026-07-14/15 결정 참고) —
# 재계산 없이 대시보드 설명 텍스트에 그대로 인용.
CONFIRMED_HEADLINE_PAIRS = [
    ("업종 x 경쟁강도(동일업종 점포수)", "H=0.097 -> 교란통제 후 0.120(오히려 증가)", "매우 견고 — 관광특구에서 약 2~3배 강해짐"),
    ("상권유형 x 업종", "H=0.077 -> 교란통제 후 0.101(증가)", "매우 견고"),
    ("업종 x 프랜차이즈 점포수", "H=0.168 -> 교란통제 후 0.078(약 절반)", "견고 — 약화됐지만 유의미하게 남음"),
    ("상권유형 x 프랜차이즈 점포수", "H=0.168 -> 교란통제 후 0.063(약 1/3)", "견고 — 약화됐지만 남음"),
]


@st.cache_data
def load_top_bottom_pairs() -> pd.DataFrame:
    return pd.read_csv(RANKINGS_DIR / "top_bottom_pairs.csv", encoding="utf-8-sig")


@st.cache_data
def load_all_districts_ranked() -> pd.DataFrame:
    """라벨(업종 또는 '전체')별 전국 상권 랭킹 원본(자르기 전) — 자치구 등 추가
    필터를 걸었을 때 그 조건 안에서 Top/Bottom을 다시 매기기 위해 쓴다.
    (top_bottom_pairs.csv는 이미 전국 Top10/Bottom10으로 잘려 있어 재랭킹 불가.)"""
    return pd.read_csv(RANKINGS_DIR / "all_districts_ranked.csv", encoding="utf-8-sig")


@st.cache_data
def load_factor_contrast_numeric() -> pd.DataFrame:
    return pd.read_csv(RANKINGS_DIR / "factor_contrast_numeric.csv", encoding="utf-8-sig")


@st.cache_data
def load_factor_contrast_categorical() -> pd.DataFrame:
    return pd.read_csv(RANKINGS_DIR / "factor_contrast_categorical.csv", encoding="utf-8-sig")


@st.cache_data
def load_common_factors() -> pd.DataFrame:
    return pd.read_csv(RANKINGS_DIR / "common_factors_summary.csv", encoding="utf-8-sig")


@st.cache_data
def load_shap_importance() -> pd.DataFrame:
    """scripts/compute_shap_importance.py 산출물 — (업종, 자치구)별 학습된 모델의
    평균 |SHAP| 요인 중요도(n_cells=표본 셀 수). 여러 자치구를 선택하거나 자치구를
    선택 안 하는 경우는 n_cells를 가중치로 대시보드가 즉석에서 재평균한다."""
    return pd.read_csv(IMPORTANCE_DIR / "shap_importance_by_induty_signgu.csv", encoding="utf-8-sig")


@st.cache_data
def load_survival_cells() -> pd.DataFrame:
    return pd.read_csv(SURVIVAL_DIR / "survival_risk_cells.csv", encoding="utf-8-sig")


@st.cache_data
def load_saturation_cells() -> pd.DataFrame:
    return pd.read_csv(SATURATION_DIR / "saturation_cells.csv", encoding="utf-8-sig")


@st.cache_data
def load_saturation_induty_summary() -> pd.DataFrame:
    return pd.read_csv(SATURATION_DIR / "saturation_by_induty_summary.csv", encoding="utf-8-sig")


@st.cache_data
def load_benchmark_matches() -> pd.DataFrame:
    return pd.read_csv(SIMILARITY_DIR / "benchmark_matches.csv", encoding="utf-8-sig")


@st.cache_data
def load_growth_all_quarters() -> pd.DataFrame:
    """train_growth_model.py가 저장한 전체 유효분기(TRAIN/VAL/HOLDOUT) + 미래(FUTURE)
    예측·후보 통합 결과. SPLIT 컬럼으로 '기준분기'별 화면 모드를 가른다.
    STDR_YYQU_CD/TARGET_QUARTER는 "20211" 같은 분기코드라 dtype=str로 강제 —
    안 그러면 CSV round-trip에서 숫자로 읽혀 앞자리 등 포맷이 깨진다."""
    return pd.read_csv(GROWTH_DIR / "growth_predictions_all_quarters.csv", encoding="utf-8-sig",
                        dtype={"STDR_YYQU_CD": str, "TARGET_QUARTER": str})


@st.cache_data
def load_induty_options() -> list:
    """rank_top_bottom.py가 이미 '상권 수 20개 이상' 기준으로 걸러낸 업종만 선택지로 노출."""
    pairs = load_top_bottom_pairs()
    options = sorted(l for l in pairs["label"].unique() if l != "전체")
    return ["전체"] + options


@st.cache_data
def load_panel_features() -> pd.DataFrame:
    """분기선택/전체기간 랭킹(Tab2)·개요 탭 추이·지역↔업종 순위처럼 사전계산 안 된
    조합을 대시보드가 즉석에서 다시 계산해야 할 때 쓰는 패널(46만행). 원본
    panel_features.parquet(147컬럼, 202MB)이 아니라 그중 대시보드가 실제로 쓰는
    컬럼만 골라낸 경량판 panel_features_dashboard.parquet(33컬럼, 23MB)을 읽는다 —
    git/Streamlit Cloud 배포용 용량 절감(scripts/build_dashboard_panel.py, decisions.md
    2026-07-23 결정 참고). panel_features.parquet이 갱신되면 그 스크립트를 다시
    실행해야 이 파일도 갱신된다."""
    return pd.read_parquet(PANEL_PATH)


@st.cache_data
def load_quarter_options() -> list:
    """패널에 존재하는 전체 분기 목록(오름차순) — Tab2/Tab6의 '기준분기' 선택지."""
    return sorted(load_panel_features()["STDR_YYQU_CD"].unique())
