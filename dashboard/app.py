"""InSight — 창업 가이드 대시보드 (new_상권분석_기획서.md 6장 시나리오 구현).

사용자가 업종(및 선택적으로 자치구)을 고르면:
  1) 그 업종의 Top10/Bottom10 상권과 차이를 만드는 요인
  2) 생존·폐업 위험 사분면
  3) 업종 포화도(레드/블루오션)
  4) 유사 상권 벤치마킹 매칭
  5) 성장 가능성(저평가-성장유망) 추천
  6) 위 전부를 합친 창업 가이드 요약
을 순서대로 보여준다. 모든 데이터는 배치 스크립트(rank_top_bottom.py,
survival_risk_analysis.py, saturation_analysis.py, similarity_matching.py,
train_growth_model.py)가 미리 계산해 둔 CSV만 읽는다 — 대시보드 자체는 아무것도
재계산하지 않는다.

실행:
    streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import theme  # noqa: E402
from data_loader import (  # noqa: E402
    CONFIRMED_HEADLINE_PAIRS,
    load_all_districts_ranked,
    load_benchmark_matches,
    load_common_factors,
    load_factor_contrast_categorical,
    load_factor_contrast_numeric,
    load_growth_all_quarters,
    load_induty_options,
    load_panel_features,
    load_quarter_options,
    load_saturation_cells,
    load_saturation_induty_summary,
    load_shap_importance,
    load_survival_cells,
    load_top_bottom_pairs,
)
from rank_top_bottom import (  # noqa: E402
    CATEGORICAL_FEATURES as RANK_CATEGORICAL_FEATURES,
    NUMERIC_FEATURES as RANK_NUMERIC_FEATURES,
    TOP_N as RANK_TOP_N,
    aggregate_across_quarters,
    build_overall_ranking,
    categorical_contrast,
    numeric_contrast,
)
from data_dictionary import flabel, rename_kr, with_friendly_values  # noqa: E402

st.set_page_config(page_title="InSight — 창업 가이드", layout="wide")

QUADRANT_COLOR = {
    "고매출-고위험(불안정)": theme.STATUS["serious"],
    "저매출-고위험(이중위험)": theme.STATUS["critical"],
    "고매출-저위험(우수안정)": theme.STATUS["good"],
    "저매출-저위험(저평가안정)": theme.CATEGORICAL[0],
    "중간": theme.INK_MUTED,
}
OCEAN_COLOR = {
    "레드오션(과포화)": theme.STATUS["critical"],
    "블루오션후보(저포화+수요확인)": theme.STATUS["good"],
    "저포화-수요약함(주의)": theme.STATUS["warning"],
    "보통": theme.INK_MUTED,
}


def fmt_won(x) -> str:
    if pd.isna(x):
        return "-"
    x = float(x)
    if abs(x) >= 1e8:
        return f"{x / 1e8:,.1f}억원"
    if abs(x) >= 1e4:
        return f"{x / 1e4:,.0f}만원"
    return f"{x:,.0f}원"


def fmt_quarter(q: str) -> str:
    return f"{q[:4]}년 {q[4:]}분기"


def pct_change(a: float, b: float) -> float:
    if pd.isna(a) or pd.isna(b) or a == 0:
        return np.nan
    return (b - a) / a * 100


def trend_direction(pct: float, threshold: float = 5.0) -> str:
    if pd.isna(pct):
        return "변화 없음"
    if pct >= threshold:
        return "증가"
    if pct <= -threshold:
        return "감소"
    return "큰 변화 없음"


def trend_category(pct: float, threshold: float = 5.0) -> str:
    if pd.isna(pct) or abs(pct) < threshold:
        return "flat"
    return "up" if pct > 0 else "down"


def overview_trend_insight(trend_q: pd.DataFrame) -> list[str]:
    """개요 탭 매출 추이 그래프용 — 초반 4분기 평균 대비 최근 4분기 평균으로
    점포수·매출합계·점포당평균매출 방향을 요약한다. 단일 분기 비교는 노이즈에
    취약해(역삼역/가구 사례 참고) 다른 배치 스크립트들과 동일하게 4분기 평균을 쓴다."""
    n = min(4, len(trend_q))
    early, recent = trend_q.head(n), trend_q.tail(n)

    stor_e, stor_r = early["TOTAL_STOR"].mean(), recent["TOTAL_STOR"].mean()
    sales_e, sales_r = early["TOTAL_SALES"].mean(), recent["TOTAL_SALES"].mean()
    per_e, per_r = early["SALES_PER_STORE"].mean(), recent["SALES_PER_STORE"].mean()
    stor_pct, sales_pct, per_pct = pct_change(stor_e, stor_r), pct_change(sales_e, sales_r), pct_change(per_e, per_r)

    lines = [
        f"- **점포수**: 초반 4분기 평균 {stor_e:,.0f}개 → 최근 4분기 평균 {stor_r:,.0f}개로 "
        f"{trend_direction(stor_pct)}({stor_pct:+.0f}%).",
        f"- **매출 합계**: {fmt_won(sales_e)} → {fmt_won(sales_r)}로 {trend_direction(sales_pct)}"
        f"({sales_pct:+.0f}%).",
        f"- **점포당 평균 매출**: {fmt_won(per_e)} → {fmt_won(per_r)}로 {trend_direction(per_pct)}"
        f"({per_pct:+.0f}%).",
    ]

    stor_cat, per_cat = trend_category(stor_pct), trend_category(per_pct)
    if stor_cat == "down" and per_cat == "up":
        synth = ("점포수는 줄어드는데 점포당 평균 매출은 늘고 있다 — 약한 점포가 정리되며 "
                 "남은 점포의 개별 성과는 오히려 좋아지는 '구조조정형' 흐름일 수 있다.")
    elif stor_cat == "up" and per_cat == "down":
        synth = ("점포수는 늘어나는데 점포당 평균 매출은 줄고 있다 — 겉보기엔 성장하는 것 "
                 "같아도 경쟁이 치열해지며 개별 점포 몫이 작아지는 '포화형' 흐름일 수 있다.")
    elif stor_cat == "up" and per_cat == "up":
        synth = "점포수와 점포당 평균 매출이 함께 늘고 있다 — 전반적으로 확장되는 국면으로 보인다."
    elif stor_cat == "down" and per_cat == "down":
        synth = "점포수와 점포당 평균 매출이 함께 줄고 있다 — 전반적으로 위축되는 국면으로 보인다."
    else:
        synth = "점포수·점포당 평균 매출 모두 큰 변화 없이 비교적 안정적인 흐름이다."
    lines.append(f"- **종합**: {synth}")
    return lines


def interpret_effect_size(d: float) -> str:
    if pd.isna(d):
        return "값을 비교할 표준편차가 0이라 계산 불가"
    ad = abs(d)
    strength = ("매우 큰 차이" if ad >= 0.8 else "뚜렷한 차이" if ad >= 0.5
                else "약한 차이" if ad >= 0.2 else "거의 차이 없음")
    direction = "Top10이 더 높음" if d >= 0 else "Top10이 더 낮음(Bottom10이 더 높음)"
    return f"{direction} · {strength} (격차 점수 {d:+.2f})"


# 각 특성이 "Top10이 더 높을 때 / 더 낮을 때" 무엇을 시사하는지의 일반적 해석.
# 업종에 따라 실제 원인은 다를 수 있어 단정("이다")이 아니라 가능성("일 가능성")으로 서술한다.
FEATURE_INSIGHT = {
    "TOT_FLPOP_CO": (
        "유동인구 총량 자체가 많은 상권일수록 매출이 높다 — 단순 통행량이 매출로 이어지는 업종일 가능성.",
        "유동인구가 적어도 매출이 높다 — 통행량보다 특정 고객층의 밀도·목적 방문이 더 중요한 업종일 가능성.",
    ),
    "PCT_ML_FLPOP": (
        "남성 유동인구 비중이 높은 상권일수록 매출이 높다 — 남성 고객 수요와 관련 있을 가능성.",
        "여성 유동인구 비중이 높은 상권일수록 매출이 높다 — 여성 고객 수요와 관련 있을 가능성.",
    ),
    "PCT_AGRDE_10_FLPOP": (
        "10대 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 10대(학생)일 가능성.",
        "10대 유동인구 비중이 낮은 상권일수록 매출이 높다 — 10대보다 다른 연령대가 주 고객층일 가능성.",
    ),
    "PCT_AGRDE_20_FLPOP": (
        "20대 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 20대일 가능성.",
        "20대 유동인구 비중이 낮은 상권일수록 매출이 높다 — 20대보다 다른 연령대가 주 고객층일 가능성.",
    ),
    "PCT_AGRDE_30_FLPOP": (
        "30대 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 30대일 가능성.",
        "30대 유동인구 비중이 낮은 상권일수록 매출이 높다 — 30대보다 다른 연령대가 주 고객층일 가능성.",
    ),
    "PCT_AGRDE_40_FLPOP": (
        "40대 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 40대일 가능성.",
        "40대 유동인구 비중이 낮은 상권일수록 매출이 높다 — 40대보다 다른 연령대가 주 고객층일 가능성.",
    ),
    "PCT_AGRDE_50_FLPOP": (
        "50대 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 50대일 가능성.",
        "50대 유동인구 비중이 낮은 상권일수록 매출이 높다 — 50대보다 다른 연령대가 주 고객층일 가능성.",
    ),
    "PCT_AGRDE_60_ABOVE_FLPOP": (
        "60대 이상 유동인구 비중이 높은 상권일수록 매출이 높다 — 주 고객층이 시니어층일 가능성.",
        "60대 이상 유동인구 비중이 낮은 상권일수록 매출이 높다 — 시니어층보다 젊은 연령대가 주 고객층일 가능성.",
    ),
    "PCT_TMZON_17_21_FLPOP": (
        "저녁(17~21시) 유동인구 비중이 높은 상권일수록 매출이 높다 — 퇴근 후 시간대 수요에 의존하는 업종일 가능성.",
        "저녁 시간대 비중이 상대적으로 낮은(낮 시간대 비중이 높은) 상권일수록 매출이 높다 — 주간 수요 중심 업종일 가능성.",
    ),
    "PCT_TMZON_21_24_FLPOP": (
        "심야(21~24시) 유동인구 비중이 높은 상권일수록 매출이 높다 — 심야 수요(야식·유흥 등)에 의존하는 업종일 가능성.",
        "심야 시간대 비중이 낮은 상권일수록 매출이 높다 — 심야보다 낮·저녁 수요 중심 업종일 가능성.",
    ),
    "FLPOP_WKEND_RATIO": (
        "주말 유동인구 비중이 높은 상권일수록 매출이 높다 — 주말 나들이·여가 수요에 의존하는 업종일 가능성.",
        "평일 유동인구 비중이 높은(주말 비중이 낮은) 상권일수록 매출이 높다 — 직장·학교 등 평일 생활권 수요에 의존하는 업종일 가능성.",
    ),
    "FCLTY_DENSITY": (
        "집객시설(학교·병원 등) 밀도가 높은 상권일수록 매출이 높다 — 목적시설 방문객의 낙수효과를 누리는 업종일 가능성.",
        "집객시설 밀도가 낮아도 매출이 높다 — 목적시설보다 상권 자체의 독립적인 흡인력이 더 중요한 업종일 가능성.",
    ),
    "VIATR_FCLTY_CO": (
        "집객시설(병원·학교 등) 수가 많은 상권일수록 매출이 높다 — 목적시설 방문객의 낙수효과를 누리는 업종일 가능성.",
        "집객시설 수가 적어도 매출이 높다 — 목적시설보다 상권 자체의 독립적인 흡인력이 더 중요한 업종일 가능성.",
    ),
    "SUBWAY_STATN_CO": (
        "지하철역이 많은(역세권) 상권일수록 매출이 높다 — 대중교통 접근성이 중요한 업종일 가능성.",
        "지하철역이 적어도 매출이 높다 — 역세권보다 주거밀집·목적방문 등 다른 요인이 더 중요한 업종일 가능성.",
    ),
    "BUS_STTN_CO": (
        "버스정류장이 많은 상권일수록 매출이 높다 — 대중교통 접근성이 중요한 업종일 가능성.",
        "버스정류장이 적어도 매출이 높다 — 대중교통 접근성보다 다른 요인이 더 중요한 업종일 가능성.",
    ),
    "SIMILR_INDUTY_STOR_CO": (
        "동일업종 경쟁점포가 많은(업종이 밀집된) 상권일수록 매출이 높다 — 같은 업종끼리 모여 손님을 끌어모으는 "
        "'집적효과'가 경쟁 부담보다 큰 업종일 가능성.",
        "동일업종 경쟁점포가 적은 상권일수록 매출이 높다 — 경쟁이 적은 독점적 위치가 유리한 업종일 가능성.",
    ),
    "STOR_CO": (
        "그 상권×업종의 전체 점포수가 많은 곳일수록 매출이 높다 — 점포가 많아도 수요 자체가 커서 개별 매출도 "
        "높은 상권일 가능성.",
        "전체 점포수가 적은 곳일수록 매출이 높다 — 소수 점포가 수요를 독점하는 상권일 가능성.",
    ),
    "FRC_STOR_CO": (
        "프랜차이즈 점포수가 많은 상권일수록 매출이 높다 — 브랜드 인지도·자본력이 유리하게 작용하는 업종일 가능성.",
        "프랜차이즈 점포수가 적어도(개인점포 중심) 매출이 높다 — 개인 매장도 충분히 경쟁력 있는 상권일 가능성.",
    ),
    "FRC_RATIO": (
        "프랜차이즈 비중이 높은 상권일수록 매출이 높다 — 브랜드 인지도·자본력이 유리하게 작용하는 업종일 가능성.",
        "프랜차이즈 비중이 낮아도(개인점포 중심) 매출이 높다 — 개인 매장도 충분히 경쟁력 있는 상권일 가능성.",
    ),
    "COMPETITION_SHARE": (
        "그 업종이 상권 내 매출·점포에서 차지하는 비중(업종 내 점유율)이 높을수록 매출이 높다 — 그 상권을 대표하는 "
        "'특화 업종'일 가능성.",
        "업종 내 점유율이 낮아도(다른 업종들 사이에 섞여 있어도) 매출이 높다 — 특화되지 않아도 잘 되는 상권일 가능성.",
    ),
    "NET_ENTRY_RATE": (
        "순증감률(개업률-폐업률)이 높은(점포가 순유입되는) 상권일수록 매출이 높다 — 사업체가 늘어나며 성장 중인 상권.",
        "순증감률이 낮거나 마이너스인(점포 수가 줄어드는) 상권일수록 매출이 높다 — 소수 강자 위주로 이미 자리잡은 "
        "안정적 상권일 가능성.",
    ),
    "OPBIZ_RT": (
        "개업률이 높은 상권일수록 매출이 높다 — 신규 진입이 활발한, 회전율이 빠른 시장일 가능성.",
        "개업률이 낮은 상권일수록 매출이 높다 — 이미 자리 잡은 곳 위주로 신규 진입이 적은, 안정적인 시장일 가능성.",
    ),
    "CLSBIZ_RT": (
        "폐업률이 높은 상권일수록 매출이 높다 — 매출은 높지만 부침도 큰(불안정한) 시장일 가능성.",
        "폐업률이 낮은 상권일수록 매출이 높다 — 안정적으로 자리잡아 폐업이 적은 시장일 가능성.",
    ),
    "STOR_PER_1K_FLPOP": (
        "유동인구 1천명당 점포수(포화도)가 높은 상권일수록 매출이 높다 — 경쟁이 치열해도 전체 수요(파이)가 커서 "
        "매출도 큰 상권일 가능성.",
        "포화도가 낮은(경쟁이 덜한) 상권일수록 매출이 높다 — 블루오션에 가까운 조건에서 매출이 잘 나오는 상권일 가능성.",
    ),
}


def feature_meaning(feature: str, d: float) -> str | None:
    if pd.isna(d) or feature not in FEATURE_INSIGHT:
        return None
    higher_text, lower_text = FEATURE_INSIGHT[feature]
    return higher_text if d >= 0 else lower_text


# ---------------------------------------------------------------- 사이드바 ----
pairs_df = load_top_bottom_pairs()
induty_options = load_induty_options()

st.sidebar.title("InSight 창업 가이드")
selected_induty = st.sidebar.selectbox("업종", induty_options, index=0)
signgu_options = sorted(pairs_df["SIGNGU_CD_NM"].dropna().unique())
selected_signgu = st.sidebar.multiselect("자치구 (선택 안 하면 전체)", signgu_options)

st.sidebar.caption(
    "데이터: 서울시 상권분석서비스(2021Q1~2026Q1, 21개 분기). "
    "업종 선택지는 그 업종이 존재하는 상권 수 20개 이상인 61개 업종 + '전체'."
)


def apply_signgu_filter(df: pd.DataFrame, col: str = "SIGNGU_CD_NM") -> pd.DataFrame:
    if selected_signgu and col in df.columns:
        return df[df[col].isin(selected_signgu)]
    return df


def signgu_scope_label() -> str:
    """선택한 자치구를 제목에 바로 쓸 수 있는 문구로 — 안 고르면 '서울시 전체',
    고르면 그 이름들을 그대로. 실제 필터링(apply_signgu_filter)과 반드시 같은
    기준(selected_signgu)을 봐야 제목과 실제 집계 범위가 어긋나지 않는다."""
    if not selected_signgu:
        return "서울시 전체"
    return ", ".join(selected_signgu)


st.title("InSight — 상권 매출 진단 및 창업 가이드")
st.caption(f"현재 선택: 업종 = **{selected_induty}**"
           + (f", 자치구 = {', '.join(selected_signgu)}" if selected_signgu else " (자치구 전체)"))

tabs = st.tabs([
    "개요", "Top10/Bottom10 & 요인", "생존·폐업 위험", "업종 포화도(레드/블루오션)",
    "유사 상권 벤치마킹", "성장 가능성 추천", "창업 가이드 요약",
])

# ============================================================== 1. 개요 ====
with tabs[0]:
    st.subheader("이 대시보드가 하는 일")
    st.markdown(
        "1. **Top10/Bottom10 도출** — 업종(또는 전체)별로 매출 상위·하위 상권을 줄세운다.\n"
        "2. **공통 요인 탐색** — 그 차이를 만드는 상권 특성(유동인구·경쟁강도·시설밀도 등)을 대조한다.\n"
        "3. **생존·폐업 위험** — 매출과 별개로 폐업압력이 낮은/높은 상권을 구분한다.\n"
        "4. **업종 포화도** — 레드오션(과포화)/블루오션 후보를 가른다.\n"
        "5. **유사 상권 벤치마킹** — 조건은 비슷한데 이미 성공한 상권을 찾아 매칭한다.\n"
        "6. **성장 가능성 추천** — 지금은 낮지만 다음 분기 성장이 예측되는 상권을 찾는다.\n\n"
        "왼쪽 사이드바에서 **업종**을 고르면 모든 탭이 그 업종 기준으로 갱신된다."
    )

    st.subheader(f"'{selected_induty}' 분기별 매출 추이 (2021Q1~2026Q1, 21개 분기)")
    st.caption(
        "사이드바의 업종·자치구 선택을 그대로 반영한 전체 기간 추이다 — 다른 탭들이 "
        "특정 시점(스냅샷) 위주라 여기서 먼저 큰 흐름(꾸준히 느는지, 원래 변동이 큰 "
        "업종인지)을 보고 들어가면 뒤 탭의 개별 예측·추천을 해석하기 쉬워진다."
    )
    trend_panel = load_panel_features()
    trend_f = trend_panel if selected_induty == "전체" else trend_panel[trend_panel["SVC_INDUTY_CD_NM"] == selected_induty]
    trend_f = apply_signgu_filter(trend_f)
    trend_q = (trend_f.groupby("STDR_YYQU_CD")
               .agg(TOTAL_SALES=("THSMON_SELNG_AMT", "sum"), TOTAL_STOR=("STOR_CO", "sum"))
               .reset_index().sort_values("STDR_YYQU_CD"))
    trend_q["SALES_PER_STORE"] = trend_q["TOTAL_SALES"] / trend_q["TOTAL_STOR"].replace(0, np.nan)
    trend_q["분기"] = trend_q["STDR_YYQU_CD"].apply(fmt_quarter)

    if trend_q.empty:
        st.info("이 조건에는 데이터가 없습니다.")
    else:
        metric_choice = st.radio(
            "지표", ["매출 합계", "점포당 평균 매출"], horizontal=True, key="overview_trend_metric",
        )
        if metric_choice == "매출 합계":
            y_vals, y_title = trend_q["TOTAL_SALES"] / 1e8, "매출 합계 (억원)"
        else:
            y_vals, y_title = trend_q["SALES_PER_STORE"] / 1e4, "점포당 평균 매출 (만원)"

        fig_trend = go.Figure(go.Scatter(
            x=trend_q["분기"], y=y_vals, mode="lines+markers", line=dict(color=theme.CATEGORICAL[0]),
        ))
        fig_trend.update_layout(**theme.base_layout(height=320))
        fig_trend.update_yaxes(title=y_title)
        st.plotly_chart(fig_trend, width="stretch")

        fig_stor = go.Figure(go.Scatter(
            x=trend_q["분기"], y=trend_q["TOTAL_STOR"], mode="lines+markers", line=dict(color=theme.INK_MUTED),
        ))
        fig_stor.update_layout(**theme.base_layout(height=160))
        fig_stor.update_yaxes(title="점포수")
        st.plotly_chart(fig_stor, width="stretch")
        st.caption(
            "아래 점포수 그래프를 위 매출 그래프와 같이 보면, 매출 변화가 '점포가 늘거나 "
            "줄어서'인지 '개별 점포 성과가 바뀌어서'인지 구분하는 데 도움이 된다 — 예를 들어 "
            "매출 합계는 늘었는데 점포수도 비슷하게 늘었다면, 점포당 평균 매출(위 라디오로 "
            "전환)로 바꿔서 실제 개별 성과가 좋아진 게 맞는지 확인해볼 것."
        )

        st.markdown(f"**지금 선택({selected_induty}"
                     + (f", {', '.join(selected_signgu)}" if selected_signgu else "")
                     + ")의 추이 요약**")
        st.markdown("\n".join(overview_trend_insight(trend_q)))
        st.caption(
            "위 요약은 노이즈에 덜 흔들리도록 특정 분기 하나가 아니라 '초반 4분기 평균 vs "
            "최근 4분기 평균'으로 비교한 것이다 — 그래도 이 조건에 해당하는 상권×업종 셀 "
            "수가 적으면(자치구를 좁게 선택할수록) 여전히 소수 셀의 급락·급등에 좌우될 수 "
            "있으니 절대적 결론보다는 참고용으로 볼 것."
        )

    st.subheader("어디서, 무엇이 잘 되는지 — 지역 ↔ 업종 순위")
    st.caption(
        "실제 창업 후보를 좁힐 때 쓰라고 만든 탐색용 그래프다. 왼쪽은 사이드바에서 고른 "
        "자치구 안에서 어떤 업종이 잘 되는지, 오른쪽은 고른 업종이 어느 자치구에서 잘 "
        "되는지를 아래에서 고른 기간으로 집계해 순위화한다."
    )
    all_quarters = sorted(trend_panel["STDR_YYQU_CD"].unique())
    q_label = {q: fmt_quarter(q) for q in all_quarters}
    q_from_label = {v: k for k, v in q_label.items()}
    range_start_label, range_end_label = st.select_slider(
        "집계 기간",
        options=[q_label[q] for q in all_quarters],
        value=(q_label[all_quarters[max(0, len(all_quarters) - 4)]], q_label[all_quarters[-1]]),
        key="rank_period_range",
    )
    range_start, range_end = q_from_label[range_start_label], q_from_label[range_end_label]
    period_quarters = [q for q in all_quarters if range_start <= q <= range_end]
    period_label = (f"{range_start_label}" if range_start == range_end
                     else f"{range_start_label}~{range_end_label}")
    recent_panel = trend_panel[trend_panel["STDR_YYQU_CD"].isin(period_quarters)]

    def ranked_bar(df: pd.DataFrame, group_col: str, metric_choice: str, chart_key: str) -> None:
        g = (df.groupby(group_col)
             .agg(TOTAL_SALES=("THSMON_SELNG_AMT", "sum"), TOTAL_STOR=("STOR_CO", "sum"))
             .reset_index())
        g["SALES_PER_STORE"] = g["TOTAL_SALES"] / g["TOTAL_STOR"].replace(0, np.nan)
        if metric_choice == "매출 합계":
            g["지표"], x_title = g["TOTAL_SALES"] / 1e8, f"매출 합계 (억원, {period_label})"
        else:
            g["지표"], x_title = g["SALES_PER_STORE"] / 1e4, f"점포당 평균 매출 (만원, {period_label})"
        g = g.sort_values("지표", ascending=False).head(15).sort_values("지표")
        fig = go.Figure(go.Bar(
            x=g["지표"], y=g[group_col], orientation="h", marker_color=theme.CATEGORICAL[0],
            customdata=g["TOTAL_STOR"],
            hovertemplate="%{y}<br>%{x:,.0f}<br>점포수(선택 기간 합) %{customdata:,.0f}개<extra></extra>",
        ))
        fig.update_layout(**theme.base_layout(height=420))
        fig.update_xaxes(title=x_title)
        st.plotly_chart(fig, width="stretch", key=chart_key)

    col_induty_rank, col_signgu_rank = st.columns(2)
    with col_induty_rank:
        if selected_signgu:
            st.markdown(f"**'{', '.join(selected_signgu)}'에서 잘 되는 업종 Top15**")
            metric_a = st.radio(
                "지표", ["매출 합계", "점포당 평균 매출"], horizontal=True, key="rank_induty_metric",
            )
            ranked_bar(apply_signgu_filter(recent_panel), "SVC_INDUTY_CD_NM", metric_a, "rank_induty_chart")
        else:
            st.info("사이드바에서 자치구를 하나 이상 선택하면, 그 지역에서 잘 되는 업종 순위가 여기 나타납니다.")

    with col_signgu_rank:
        if selected_induty != "전체":
            st.markdown(f"**'{selected_induty}' 업종이 잘 되는 자치구 Top15**")
            metric_b = st.radio(
                "지표", ["매출 합계", "점포당 평균 매출"], horizontal=True, key="rank_signgu_metric",
            )
            induty_recent = recent_panel[recent_panel["SVC_INDUTY_CD_NM"] == selected_induty]
            ranked_bar(induty_recent, "SIGNGU_CD_NM", metric_b, "rank_signgu_chart")
        else:
            st.info("사이드바에서 업종을 선택하면, 그 업종이 잘 되는 자치구 순위가 여기 나타납니다.")

    if selected_signgu or selected_induty != "전체":
        st.caption(
            "⚠️ '점포당 평균 매출'은 점포수가 적을수록 소수 매장 실적에 좌우돼 튈 수 있다 — "
            "막대에 마우스를 올리면 선택 기간 점포수 합계를 같이 보여주니, 점포수가 너무 "
            "적은 항목은 참고용으로만 볼 것. 오른쪽(업종→자치구) 그래프는 '지금 선택한 "
            "자치구'와 무관하게 서울 전체 자치구를 대상으로 순위를 매긴다 — 다른 지역 "
            "후보를 찾아보는 용도라 사이드바 자치구 필터를 일부러 적용하지 않았다."
        )

# ============================================================ 2. Top/Bottom ==
with tabs[1]:
    st.subheader(f"'{selected_induty}' 기준 AI 모델 요인 중요도 (SHAP) — {signgu_scope_label()}")
    st.caption(
        "아래 'Top vs Bottom 특성 대조'가 매출 상위 10곳과 하위 10곳이라는 극단값만 "
        "비교하는 것과 달리, 이 랭킹은 학습된 예측 모델(Layer1 XGBoost)이 이 업종·"
        "자치구 데이터 전체에서 실제로 어떤 요인에 얼마나 의존해 매출을 예측했는지를 "
        "SHAP 기여도(절대값 평균, log매출 스케일)로 잰 것이다. 관점이 달라 아래 "
        "대조와 순서가 다를 수 있다."
    )
    shap_imp_df = load_shap_importance()
    imp_feature_cols = [c for c in shap_imp_df.columns if c not in ("label", "SIGNGU_CD_NM", "n_cells")]
    imp_scope = shap_imp_df[shap_imp_df["label"] == selected_induty]
    imp_scope = apply_signgu_filter(imp_scope)
    n_cells_total = int(imp_scope["n_cells"].sum())

    if n_cells_total == 0:
        st.info("이 조건(업종·자치구)에 해당하는 데이터가 없어 요인 중요도를 계산할 수 없습니다.")
    else:
        weights = imp_scope["n_cells"]
        weighted_importance = imp_scope[imp_feature_cols].mul(weights, axis=0).sum() / weights.sum()
        top_importance = weighted_importance.sort_values(ascending=False).head(8)

        if n_cells_total < 20:
            st.warning(f"표본이 {n_cells_total}개 상권x분기 셀로 적어 참고용으로만 보세요.")
        else:
            st.caption(f"표본: {n_cells_total:,}개 상권x분기 셀 기준")

        imp_feature_kr = [flabel(f) for f in top_importance.index]
        fig_imp = go.Figure(go.Bar(
            y=imp_feature_kr, x=top_importance.values, orientation="h", marker_color=theme.CATEGORICAL[1],
        ))
        fig_imp.update_layout(**theme.base_layout(height=360))
        fig_imp.update_yaxes(autorange="reversed")
        fig_imp.update_xaxes(title="SHAP 중요도 (평균 |기여도|, log매출 스케일)")
        st.plotly_chart(fig_imp, width="stretch")

        imp_table = pd.DataFrame({"feature": top_importance.index, "importance": top_importance.values})
        imp_table["feature"] = imp_table["feature"].map(flabel)
        imp_table["importance"] = imp_table["importance"].map(lambda v: f"{v:.4f}")
        st.dataframe(rename_kr(imp_table), hide_index=True, width="stretch")

    st.divider()
    st.subheader(f"'{selected_induty}' 기준 Top10 / Bottom10 상권 — {signgu_scope_label()}")

    quarter_options = load_quarter_options()
    latest_quarter = quarter_options[-1]
    period_labels = ["전체기간 (21개 분기 평균)"] + [
        fmt_quarter(q) + (" [최신]" if q == latest_quarter else "") for q in quarter_options
    ]
    period_choice = st.selectbox("기준 분기", period_labels, index=len(period_labels) - 1)

    if period_choice.startswith("전체기간"):
        period_mode, selected_quarter = "ALL", None
    else:
        selected_quarter = next(q for q in quarter_options if period_choice.startswith(fmt_quarter(q)))
        period_mode = "QUARTER"
    is_latest_quarter_mode = (period_mode == "QUARTER" and selected_quarter == latest_quarter)

    if is_latest_quarter_mode and not selected_signgu:
        # 최신분기 + 자치구 필터 없음 -> 배치로 미리 계산해 둔 전국 Top10/Bottom10을 그대로 쓴다.
        pairs_f = pairs_df[pairs_df["label"] == selected_induty]
        top_df = pairs_f[pairs_f["RANK_GROUP"] == "TOP"].sort_values("RANK")
        bottom_df = pairs_f[pairs_f["RANK_GROUP"] == "BOTTOM"].sort_values("RANK")
        numeric_df = load_factor_contrast_numeric()
        nc = numeric_df[numeric_df["label"] == selected_induty].head(8)
        cat_df = load_factor_contrast_categorical()
        cc = cat_df[cat_df["label"] == selected_induty]
    elif is_latest_quarter_mode and selected_signgu:
        # 최신분기 + 자치구 필터 -> all_districts_ranked.csv(라벨별 전국 랭킹 원본,
        # 자르기 전)를 불러와 자치구로 먼저 거른 뒤 재정렬한다(파케이 전체를 안 읽어도 됨).
        st.caption(
            "자치구를 선택하면 전국 Top10 중 그 자치구에 속한 것만 보여주는 게 아니라, "
            "그 자치구 안에서 다시 순위를 매깁니다."
        )
        full = load_all_districts_ranked()
        full_label = full[full["label"] == selected_induty]
        local = full_label[full_label["SIGNGU_CD_NM"].isin(selected_signgu)].sort_values(
            "THSMON_SELNG_AMT", ascending=False).reset_index(drop=True)
        top_n = min(RANK_TOP_N, len(local) // 2)

        if top_n == 0:
            st.warning(
                f"'{selected_induty}' 업종이 선택한 자치구({', '.join(selected_signgu)})에는 "
                f"{len(local)}개 상권밖에 없어 Top/Bottom을 나눌 수 없습니다. "
                "자치구를 더 넓게 선택하거나 필터를 해제해 보세요."
            )
            top_df, bottom_df, nc, cc = local.iloc[0:0], local.iloc[0:0], pd.DataFrame(), pd.DataFrame()
        else:
            top_df = local.head(top_n).assign(RANK_GROUP="TOP", RANK=range(1, top_n + 1))
            bottom_df = local.tail(top_n).assign(RANK_GROUP="BOTTOM", RANK=range(1, top_n + 1))
            nc = numeric_contrast(top_df, bottom_df, full_label, RANK_NUMERIC_FEATURES).head(8)
            top_named = with_friendly_values(top_df, "TRDAR_CLUSTER")
            bottom_named = with_friendly_values(bottom_df, "TRDAR_CLUSTER")
            cc = pd.DataFrame([categorical_contrast(top_named, bottom_named, c) for c in RANK_CATEGORICAL_FEATURES])
    else:
        # 최신분기가 아닌 다른 분기, 또는 "전체기간" 선택 -> 사전계산된 CSV가 없어
        # panel_features.parquet을 직접 불러와 그 자리에서 다시 집계·랭킹한다.
        st.caption(
            "전국 Top10/Bottom10 " + ("21개 분기 평균 기준입니다." if period_mode == "ALL"
                                    else f"{fmt_quarter(selected_quarter)} 스냅샷 기준입니다.")
            + " 자치구를 고르면 그 안에서 다시 순위를 매깁니다."
        )
        panel = load_panel_features()
        scope_df = panel if period_mode == "ALL" else panel[panel["STDR_YYQU_CD"] == selected_quarter]

        if selected_induty == "전체":
            aggregated = build_overall_ranking(scope_df)
        else:
            aggregated = aggregate_across_quarters(scope_df[scope_df["SVC_INDUTY_CD_NM"] == selected_induty], "TRDAR_CD")

        local = apply_signgu_filter(aggregated).sort_values("THSMON_SELNG_AMT", ascending=False).reset_index(drop=True)
        top_n = min(RANK_TOP_N, len(local) // 2)

        if len(aggregated) == 0:
            st.warning(f"'{selected_induty}' 업종은 이 기간에 데이터가 없습니다.")
            top_df, bottom_df, nc, cc = local.iloc[0:0], local.iloc[0:0], pd.DataFrame(), pd.DataFrame()
        elif top_n == 0:
            st.warning(
                f"이 조건({fmt_quarter(selected_quarter) if selected_quarter else '전체기간'}"
                f"{', ' + ', '.join(selected_signgu) if selected_signgu else ''})에는 "
                f"{len(local)}개 상권밖에 없어 Top/Bottom을 나눌 수 없습니다."
            )
            top_df, bottom_df, nc, cc = local.iloc[0:0], local.iloc[0:0], pd.DataFrame(), pd.DataFrame()
        else:
            top_df = local.head(top_n).assign(RANK_GROUP="TOP", RANK=range(1, top_n + 1))
            bottom_df = local.tail(top_n).assign(RANK_GROUP="BOTTOM", RANK=range(1, top_n + 1))
            # 표준화 효과크기의 분모(표준편차)는 자치구로 좁힌 소표본이 아니라
            # 그 기간·업종 전체 분포를 그대로 써서 부풀려지는 걸 피한다(decisions.md
            # 2026-07-17 원칙과 동일 — 분기/전체기간 선택으로 확장해도 그대로 유지).
            nc = numeric_contrast(top_df, bottom_df, aggregated, RANK_NUMERIC_FEATURES).head(8)
            top_named = with_friendly_values(top_df, "TRDAR_CLUSTER")
            bottom_named = with_friendly_values(bottom_df, "TRDAR_CLUSTER")
            cc = pd.DataFrame([categorical_contrast(top_named, bottom_named, c) for c in RANK_CATEGORICAL_FEATURES])

    show_cols = ["RANK", "TRDAR_CD_NM", "SIGNGU_CD_NM", "TRDAR_SE_CD_NM", "THSMON_SELNG_AMT"]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Top{len(top_df)}**" if len(top_df) else "**Top**")
        d = top_df[show_cols].copy() if len(top_df) else pd.DataFrame(columns=show_cols)
        d["THSMON_SELNG_AMT"] = d["THSMON_SELNG_AMT"].apply(fmt_won)
        st.dataframe(rename_kr(d), hide_index=True, width="stretch")
    with col2:
        st.markdown(f"**Bottom{len(bottom_df)}**" if len(bottom_df) else "**Bottom**")
        d = bottom_df[show_cols].copy() if len(bottom_df) else pd.DataFrame(columns=show_cols)
        d["THSMON_SELNG_AMT"] = d["THSMON_SELNG_AMT"].apply(fmt_won)
        st.dataframe(rename_kr(d), hide_index=True, width="stretch")

    if len(top_df) == 0 and (not selected_signgu):
        st.info("이 조건에서 Top/Bottom 데이터가 없습니다.")

    st.subheader("Top vs Bottom 특성 대조 (격차가 큰 순 상위 8개)")
    st.caption(
        "막대는 원 단위·인원수·비율 등 서로 다른 척도를 그대로 비교하면 값이 큰 특성 "
        "하나만 보이고 나머지는 눌려서 안 보이는 문제가 있어, 척도를 통일한 "
        "'격차 점수'(그 업종 전국 분포의 표준편차를 기준으로, 몇 배만큼 차이나는지 나타낸 값)로 "
        "그린다. 실제 평균값은 아래 표에서 확인."
    )
    if len(nc):
        feature_kr = nc["feature"].map(flabel)
        colors = [theme.CATEGORICAL[0] if v >= 0 else theme.CATEGORICAL[5] for v in nc["std_effect_size"]]
        fig = go.Figure(go.Bar(
            y=feature_kr, x=nc["std_effect_size"], orientation="h", marker_color=colors,
        ))
        fig.update_layout(**theme.base_layout(height=380))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="격차 점수 (+ = Top이 높음, - = Bottom이 높음)")
        st.plotly_chart(fig, width="stretch")

        st.markdown("**지표 해석**")
        interp_lines = []
        for _, row in nc.iterrows():
            d = row["std_effect_size"]
            interp_lines.append(f"- **{flabel(row['feature'])}**: {interpret_effect_size(d)}")
            meaning = feature_meaning(row["feature"], d)
            if meaning:
                interp_lines.append(f"  - {meaning}")
        st.markdown("\n".join(interp_lines))
        st.caption(
            "'격차 점수'는 그 업종·기간 전체 상권의 표준편차를 기준으로 잰 것이라, "
            "업종마다 원래 편차가 큰 지표(예: 유동인구)와 작은 지표를 같은 잣대로 "
            "비교할 수 있다. 다만 상관관계이지 인과관계를 증명하진 않는다 — 절대 수치는 "
            "아래 표에서 확인."
        )

        st.markdown("**실제 평균값**")
        raw = nc[["feature", "top_mean", "bottom_mean", "diff"]].copy()
        raw["feature"] = feature_kr
        for c in ["top_mean", "bottom_mean", "diff"]:
            raw[c] = raw[c].map(lambda v: f"{v:,.3f}")
        st.dataframe(rename_kr(raw), hide_index=True, width="stretch")
    else:
        st.info("특성 대조를 계산할 데이터가 없습니다.")

    if len(cc):
        st.markdown("**범주형 특성(상권유형·클러스터·자치구) 대조**")
        cc_show = cc[["feature", "top_dominant", "bottom_dominant"]].copy()
        cc_show["feature"] = cc_show["feature"].map(flabel)
        st.dataframe(rename_kr(cc_show), hide_index=True, width="stretch")

# ============================================================ 3. 생존위험 ===
with tabs[2]:
    st.subheader("생존·폐업 위험 사분면")
    st.caption(
        "위험지수는 '같은 업종 내' 상대 백분위다 — 절대 폐업률이 아니라 그 업종 평균 대비 "
        "상대적으로 위험한지를 뜻한다. 점포수가 적은 셀(중앙값 5.6개)은 폐업률 자체가 "
        "분기별로 크게 출렁일 수 있어 참고용으로 해석할 것."
    )
    surv = load_survival_cells()
    surv_f = apply_signgu_filter(surv if selected_induty == "전체" else surv[surv["SVC_INDUTY_CD_NM"] == selected_induty])
    plot_df = surv_f.sample(min(3000, len(surv_f)), random_state=42) if len(surv_f) > 3000 else surv_f

    fig = go.Figure()
    for q, color in QUADRANT_COLOR.items():
        sub = plot_df[plot_df["QUADRANT"] == q]
        fig.add_trace(go.Scatter(
            x=sub["SALES_PCTL_IN_INDUTY"], y=sub["RISK_PCTL_IN_INDUTY"], mode="markers", name=q,
            marker=dict(color=color, size=7, opacity=0.7),
            text=sub["TRDAR_CD_NM"] + " / " + sub["SVC_INDUTY_CD_NM"],
            hovertemplate="%{text}<br>매출백분위=%{x:.0f}, 위험백분위=%{y:.0f}<extra></extra>",
        ))
    fig.update_layout(**theme.base_layout(height=460, multi_legend=True))
    fig.update_xaxes(title="업종 내 매출 백분위")
    fig.update_yaxes(title="업종 내 위험지수 백분위")
    st.plotly_chart(fig, width="stretch")

    with st.expander("이 그래프 읽는 법 (점이 안 보이거나 개수가 안 맞을 때)"):
        st.markdown(
            "- **점 하나 = 분기가 아니라 '상권×업종' 조합 하나.** 21개 분기 시계열을 "
            "최근 4개 분기 평균(매출·폐업률)과 21개 분기 전체 추세로 압축한 스냅샷이라, "
            "분기를 넘겨도 그래프 자체는 바뀌지 않는다.\n"
            "- **관측 분기가 8개 미만인 상권×업종은 아예 집계에서 빠진다.** 표본이 "
            "너무 적어 통계적으로 믿기 어렵기 때문.\n"
            "- **최근 4개 분기(2025Q2~2026Q1)에 데이터가 없는 상권은 매출 백분위를 "
            "계산할 수 없어 점이 그래프에 찍히지 않는다** — 폐업 등으로 최근 데이터가 "
            "끊긴 경우로, 아래 Top10 표나 원본 데이터에는 남아있을 수 있다.\n"
            "- **아래 Top10 표는 '고매출·고위험'/'저매출·저위험' 같은 극단 사분면(상·하위 "
            "30%)에 속한 상권만 보여준다.** 필터링된 상권 수가 표에 나온 건수보다 많다면, "
            "나머지는 '중간' 사분면(그래프엔 회색 점으로 표시)에 속해 표에서 빠진 것.\n"
            "- 여기 나오는 행 하나는 그 분기·그 상권에 있던 **점포 전체를 합산한 값**이다 "
            "(예: 점포수 5개면 매출·폐업률도 5개 점포 합산/평균). 개별 점포를 추적한 "
            "데이터가 아니다."
        )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**저매출-저위험(저평가안정) Top10**")
        d = surv_f[surv_f["QUADRANT"] == "저매출-저위험(저평가안정)"].sort_values("RISK_PCTL_IN_INDUTY").head(10)
        st.dataframe(rename_kr(d[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM", "RECENT_CLSBIZ_RT"]]),
                     hide_index=True, width="stretch")
    with col2:
        st.markdown("**저매출-고위험(이중위험) Top10 — 주의**")
        d = surv_f[surv_f["QUADRANT"] == "저매출-고위험(이중위험)"].sort_values(
            "RECENT_CLSBIZ_RT", ascending=False).head(10)
        st.dataframe(rename_kr(d[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM", "RECENT_CLSBIZ_RT"]]),
                     hide_index=True, width="stretch")

# ============================================================ 4. 포화도 ====
with tabs[3]:
    st.subheader("업종 포화도 — 레드오션 / 블루오션")
    st.caption(
        "이 패널은 매출이 이미 잡힌 상권x업종만 있어 '완전 백지시장'은 찾을 수 없다 — "
        "여기서 블루오션은 '진출 사례는 있지만 상대적으로 덜 포화된' 곳을 뜻한다."
    )
    if selected_induty == "전체":
        summary = load_saturation_induty_summary().sort_values("median_stor_per_1k_flpop", ascending=False)
        fig = go.Figure(go.Bar(x=summary["median_stor_per_1k_flpop"].head(15),
                                y=summary["SVC_INDUTY_CD_NM"].head(15), orientation="h",
                                marker_color=theme.CATEGORICAL[5]))
        fig.update_layout(**theme.base_layout(
            title="업종별 유동인구 1천명당 점포수 중앙값 (밀도 높은 순 Top15 — '어딜 가나 레드오션'인 업종)",
            height=440))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "이 그래프는 상권별 비교가 아니라 **업종 자체의 전국적 포화 성향**이다 — "
            "여기 상위에 있는 업종은 어느 상권을 고르든 상대적으로 경쟁이 치열한(레드오션에 "
            "가까운) 업종이라는 뜻. 특정 상권의 좋고 나쁨과는 무관하며, '이 업종을 시작할지'를 "
            "가늠하는 참고용이다. 업종을 하나 선택하면 그 업종 안에서 상권별 포화도를 "
            "비교하는 그래프로 바뀐다."
        )
        st.dataframe(rename_kr(summary), hide_index=True, width="stretch")
    else:
        sat = load_saturation_cells()
        sat_f = apply_signgu_filter(sat[sat["SVC_INDUTY_CD_NM"] == selected_induty])
        fig = go.Figure()
        for cls, color in OCEAN_COLOR.items():
            sub = sat_f[sat_f["OCEAN_CLASS"] == cls]
            fig.add_trace(go.Bar(
                x=sub["TRDAR_CD_NM"], y=sub["SATURATION_PCTL"], name=cls, marker_color=color,
            ))
        fig.update_layout(**theme.base_layout(height=420, multi_legend=True))
        fig.update_xaxes(title="", showticklabels=False)
        fig.update_yaxes(title="포화도 백분위(높을수록 과포화)")
        st.plotly_chart(fig, width="stretch")

        with st.expander("이 그래프 읽는 법"):
            st.markdown(
                "- **막대 하나 = 이 업종이 있는 상권 하나.** X축 라벨은 숨겨져 있어 어떤 "
                "상권인지는 아래 '블루오션 후보' 표에서 확인해야 한다.\n"
                "- **Y축(포화도 백분위)**은 '유동인구 1천명당 점포수'를 **같은 업종 내에서** "
                "백분위로 환산한 값(0=제일 여유, 100=제일 과포화). 절대적인 경쟁 강도가 아니라 "
                "이 업종 안에서의 상대적 위치다.\n"
                "- 🔴 **레드오션(과포화)**: 포화도 상위 20% — 공급이 업종 평균보다 훨씬 많음.\n"
                "- 🟢 **블루오션후보(저포화+수요확인)**: 포화도 하위 20%면서 유동인구·유동인구당매출도 "
                "업종 내 중앙값 이상 — 공급은 적은데 손님(수요)은 있는 곳.\n"
                "- 🟡 **저포화-수요약함(주의)**: 포화도는 하위 20%로 낮지만 수요 조건을 통과 못한 곳 "
                "— 공급이 적은 게 아니라 **손님 자체가 없어서 아무도 안 들어간 '죽은 상권'일 수 "
                "있다.** 막대가 낮다고 무조건 좋은 신호가 아니라는 뜻 — 반드시 색(🟢 vs 🟡)을 "
                "같이 봐야 한다.\n"
                "- ⚪ **보통**: 나머지(포화도 백분위 20~80).\n"
                "- 이 데이터는 이미 매출이 잡힌 상권×업종만 있어 '한 번도 진출한 적 없는 완전 "
                "백지 상권'은 애초에 포함되지 않는다 — 여기서 '블루오션'은 무주공산이 아니라 "
                "**'진출 사례는 있지만 상대적으로 덜 포화된 곳'**을 뜻한다."
            )

        st.markdown("**블루오션 후보 (저포화 + 수요확인)**")
        blue = sat_f[sat_f["OCEAN_CLASS"] == "블루오션후보(저포화+수요확인)"].sort_values("SATURATION_PCTL")
        st.dataframe(rename_kr(blue[["TRDAR_CD_NM", "SIGNGU_CD_NM", "SATURATION_PCTL",
                                     "AVG_TOT_FLPOP_CO", "AVG_SALES_PER_FLPOP"]]),
                     hide_index=True, width="stretch")

# ======================================================== 5. 유사상권매칭 ==
with tabs[4]:
    st.subheader("유사 상권 벤치마킹 매칭")
    if selected_induty == "전체":
        st.info("업종을 특정해야 매칭이 의미가 있습니다(카페와 세탁소를 같은 잣대로 비교할 수 없음). "
                "사이드바에서 업종을 선택하세요. 아래는 업종별 요약입니다.")
        from data_loader import SIMILARITY_DIR  # noqa: E402
        summary = pd.read_csv(SIMILARITY_DIR / "benchmark_match_summary_by_induty.csv", encoding="utf-8-sig")
        st.dataframe(rename_kr(summary.sort_values("median_sales_premium", ascending=False)),
                     hide_index=True, width="stretch")
        st.caption(
            "median_sales_premium(매출 프리미엄 중앙값)이 큰 업종일수록, 조건이 비슷한 상권끼리도 "
            "매출 격차가 크게 벌어진다는 뜻 — 즉 '입지 조건 외의 운영 역량 차이'가 매출을 크게 "
            "가르는 업종이라 벤치마킹 전략이 유효할 가능성이 높다. median_feature_distance가 "
            "작을수록 업종 내 상권들의 조건 자체가 서로 비슷해 매칭 신뢰도가 높다."
        )
    else:
        matches = load_benchmark_matches()
        m_f = apply_signgu_filter(matches[matches["SVC_INDUTY_CD_NM"] == selected_induty])
        if len(m_f) == 0:
            st.warning("이 조건에 매칭 결과가 없습니다(표본 부족 업종이거나 자치구 필터가 너무 좁을 수 있음).")
        else:
            candidates = sorted(m_f["TRDAR_CD_NM"].unique())
            picked = st.selectbox("상권 선택 (매출 하위 70% 후보만 매칭 대상)", ["(선택 안 함 — 전체 보기)"] + candidates)
            view = m_f if picked == "(선택 안 함 — 전체 보기)" else m_f[m_f["TRDAR_CD_NM"] == picked]
            view = view.sort_values(["CANDIDATE_SALES_PCTL", "RANK"])
            d = view[["TRDAR_CD_NM", "CANDIDATE_SALES_PCTL", "RANK", "BENCHMARK_TRDAR_CD_NM",
                      "BENCHMARK_SIGNGU_CD_NM", "FEATURE_DISTANCE", "SALES_PREMIUM_RATIO"]].copy()
            d["SALES_PREMIUM_RATIO"] = d["SALES_PREMIUM_RATIO"].apply(lambda v: f"{v:,.1f}배")
            st.dataframe(rename_kr(d), hide_index=True, width="stretch")

            with st.expander("이 표 읽는 법"):
                rank_kr = flabel("RANK")
                dist_kr = flabel("FEATURE_DISTANCE")
                premium_kr = flabel("SALES_PREMIUM_RATIO")
                st.markdown(
                    "- 여기 나오는 상권은 전부 **그 업종 매출 하위 70% 후보**다 — 매출 상위 30%는 "
                    "'이미 잘 되는 성공사례'로 따로 빼서 벤치마크 풀(대상)로만 쓰이고, 후보 목록에는 "
                    "나오지 않는다.\n"
                    "- 매칭은 **매출과 무관한 특성**(유동인구 구성·시간대, 집객시설 밀도, 경쟁강도, "
                    "프랜차이즈비중, 상권유형·클러스터)만으로 계산한다 — 매출을 기준으로 매출이 "
                    "비슷한 곳을 찾으면 순환논리가 되기 때문에, '조건이 비슷한 곳'을 찾는다.\n"
                    f"- **{rank_kr}**: 후보 1곳당 조건이 가장 가까운 성공사례 최대 3곳(1이 가장 비슷함).\n"
                    f"- **{dist_kr}**: 표준화된 특성 공간에서의 거리. 절대적인 기준값은 없고, "
                    "**작을수록 조건이 더 비슷하다**는 상대적 신호로만 봐야 한다.\n"
                    f"- **{premium_kr}**: 벤치마크 매출 ÷ 후보 매출. 예: 3.5배면 '조건은 "
                    "비슷한데 저 상권은 매출이 3.5배 높다' → 그만큼 개선 여지(포텐셜)가 있다는 신호.\n"
                    f"- ⚠️ **배율이 크다고 무조건 좋은 신호는 아니다.** {dist_kr}가 함께 "
                    "작아야 신뢰할 수 있다 — 거리가 큰데 배율만 큰 경우는 조건이 사실 안 비슷한데 "
                    "우연히 매출차이가 커 보이는 것일 수 있다. 또한 후보 매출이 0에 가까운 극소수 "
                    "케이스는 배율이 수백만 배까지 튈 수 있으니(중앙값 7.3배 vs 평균 238배로 왜곡됨을 "
                    "확인함), 극단적으로 큰 배율은 액면 그대로 믿지 말 것."
                )

# ============================================================ 6. 성장추천 ==
with tabs[5]:
    st.subheader("성장 가능성 추천")
    growth_all = load_growth_all_quarters()

    g_quarter_split = growth_all.drop_duplicates("STDR_YYQU_CD").set_index("STDR_YYQU_CD")["SPLIT"]
    g_quarters = sorted(g_quarter_split.index)
    g_labels = [fmt_quarter(q) for q in g_quarters]
    g_choice = st.selectbox(
        "기준 분기 (이 분기의 조건으로 다음 분기 성장을 예측)", g_labels, index=len(g_labels) - 1,
    )
    g_selected_quarter = g_quarters[g_labels.index(g_choice)]
    g_split = g_quarter_split[g_selected_quarter]
    scope = growth_all[growth_all["STDR_YYQU_CD"] == g_selected_quarter]
    target_q = scope["TARGET_QUARTER"].iloc[0] if scope["TARGET_QUARTER"].notna().any() else None
    target_label = fmt_quarter(target_q) if target_q else "(다음 분기, 아직 미관측)"

    if g_split == "TRAIN":
        st.warning(
            f"⚠️ {fmt_quarter(g_selected_quarter)}는 모델이 학습할 때 이미 본 구간입니다 — "
            "여기서 예측이 실제와 잘 맞는 건 당연합니다(이미 외운 데이터를 맞히는 셈이라 "
            "정확도가 실제보다 좋게 보일 수 있음). 모델 동작을 참고로 살펴보는 용도로만 쓰고, "
            "'이 모델을 믿어도 되는가'의 근거로는 아래 [검증] 태그가 붙은 분기를 보세요."
        )
    elif g_split in ("VAL", "HOLDOUT"):
        st.success(
            f"✓ {fmt_quarter(g_selected_quarter)}는 모델이 학습 때 한 번도 보지 않은 구간입니다 — "
            f"{target_label} 실제 성장과 비교한 아래 결과가 이 모델을 믿어도 되는지의 진짜 근거입니다."
        )
    else:
        st.info(
            f"{fmt_quarter(g_selected_quarter)}는 가장 최신 분기라 {target_label} 실측이 아직 없습니다 — "
            "아래는 정답을 확인할 수 없는 '진짜 예측'입니다(신뢰도는 위에서 [검증] 분기를 골라 확인하세요)."
        )

    if g_split != "FUTURE":
        tmp = scope.dropna(subset=["ACTUAL_GROWTH_LOG"]).copy()
        tmp["decile"] = pd.qcut(tmp["PRED_GROWTH_LOG"], 10, labels=False, duplicates="drop")
        dec = tmp.groupby("decile").agg(
            예측성장=("PRED_GROWTH_LOG", "mean"), 실제성장=("ACTUAL_GROWTH_LOG", "mean")
        ).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=dec["decile"] + 1, y=dec["실제성장"], name=f"실제 성장률(log, {target_label})",
                              marker_color=theme.CATEGORICAL[1]))
        fig.add_trace(go.Scatter(x=dec["decile"] + 1, y=dec["예측성장"], name="예측 성장률(log)", mode="lines+markers",
                                  line=dict(color=theme.CATEGORICAL[5])))
        fig.update_layout(**theme.base_layout(
            title="예측 성장률 십분위(1=가장 낮음~10=가장 높음)별 실제 성장률 — 단조 증가하면 신호가 실재함",
            height=380))
        st.plotly_chart(fig, width="stretch")

        rho, _ = spearmanr(tmp["ACTUAL_GROWTH_LOG"], tmp["PRED_GROWTH_LOG"])
        direction_acc = float(np.mean(np.sign(tmp["ACTUAL_GROWTH_LOG"]) == np.sign(tmp["PRED_GROWTH_LOG"])))
        st.caption(f"{fmt_quarter(g_selected_quarter)}→{target_label} 기준: "
                   f"예측·실제 순위 일치도={rho:.3f}, 방향적중률={direction_acc:.1%}"
                   + ("  (학습구간 — 참고용 수치, 정확도 근거 아님)" if g_split == "TRAIN" else ""))
        st.caption(
            "⚠️ 이 검증 그래프는 **사이드바의 업종·자치구 선택과 무관하게, 그 분기 전체 "
            "상권×업종을 다 합쳐서** 계산한다 — 그래서 업종·자치구를 바꿔도 이 그래프는 안 "
            "바뀌고 '기준 분기'를 바꿀 때만 모양이 달라진다. 업종·자치구별로 먼저 쪼개면 "
            "구간(10분위)당 표본이 너무 적어져 검증 자체가 불안정해지기 때문에, 모델 신뢰도 "
            "검증은 전체 기준으로 하고, 아래 추천 후보 목록에만 업종·자치구 필터를 적용한다."
        )

    st.subheader(f"'{selected_induty}' 저평가-성장유망 후보 ({signgu_scope_label()}, "
                 f"{fmt_quarter(g_selected_quarter)} 기준, {target_label} 예측)")
    st.caption(
        "'저평가-성장유망'은 **그 분기·그 업종 안에서 현재 매출이 하위 50%(저평가)이면서 "
        "예측 성장률은 상위 30%(성장유망)인 상권×업종**을 뜻한다. 극단적으로 매출이 작은 "
        "셀(월 100만원 미만)은 로그 성장률이 왜곡되기 쉬워 후보에서 제외했다."
    )
    st.caption(
        "⚠️ 전체 21개 분기 후보(82,807건)를 집계해보면, **82.3%는 '이전 분기보다 현재 "
        "분기 매출이 낮아진' 셀이고, 그중 54.3%는 '급락 후 다음 분기에 다시 회복'하는 "
        "U자형 패턴**이다 — 즉 이 목록의 상당수는 '원래 꾸준히 작다가 곧 뜨는 곳'이 아니라 "
        "'일시적으로 매출이 훅 떨어졌다가 평균 수준으로 되돌아가는 곳'이다. 모델이 현재 "
        "매출수준을 '평균회귀 신호'로 학습하기 때문에, 최근에 급락한 셀일수록 저평가+"
        "성장유망 조건에 동시에 걸리기 쉽다 — 아래 표의 이전/다음 분기 매출을 함께 보고 "
        "'꾸준한 성장'인지 '일시적 반등'인지 구분해서 볼 것."
    )
    g_f = scope[scope["CANDIDATE_TYPE"] == "저평가-성장유망"]
    if selected_induty != "전체":
        g_f = g_f[g_f["SVC_INDUTY_CD_NM"] == selected_induty]
    g_f = apply_signgu_filter(g_f).sort_values("PRED_GROWTH_PCTL_IN_INDUTY", ascending=False).head(20)

    # 이전/다음 분기 매출은 별도 로드 없이 growth_all 자체를 자기조인해서 붙인다 —
    # 같은 상권x업종의 다른 분기 행도 이미 growth_all 안에 존재하기 때문
    # (역삼역/가구 사례처럼 로그성장률이 급락-반등 아티팩트인지 표에서 바로 보이게).
    g_idx = g_quarters.index(g_selected_quarter)
    prev_q = g_quarters[g_idx - 1] if g_idx > 0 else None
    join_cols = ["TRDAR_CD", "SVC_INDUTY_CD_NM"]
    if prev_q:
        prev_sales = (growth_all[growth_all["STDR_YYQU_CD"] == prev_q][join_cols + ["THSMON_SELNG_AMT"]]
                      .rename(columns={"THSMON_SELNG_AMT": "PREV_Q_SALES"}))
        g_f = g_f.merge(prev_sales, on=join_cols, how="left")
    else:
        g_f = g_f.assign(PREV_Q_SALES=np.nan)
    if target_q:
        next_sales = (growth_all[growth_all["STDR_YYQU_CD"] == target_q][join_cols + ["THSMON_SELNG_AMT"]]
                      .rename(columns={"THSMON_SELNG_AMT": "NEXT_Q_SALES"}))
        g_f = g_f.merge(next_sales, on=join_cols, how="left")
    else:
        g_f = g_f.assign(NEXT_Q_SALES=np.nan)

    show_cols = ["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM", "PREV_Q_SALES", "THSMON_SELNG_AMT",
                 "NEXT_Q_SALES", "CURRENT_SALES_PCTL_IN_INDUTY", "PRED_GROWTH_PCTL_IN_INDUTY"]
    if g_split != "FUTURE":
        show_cols.append("ACTUAL_GROWTH_LOG")  # 회고 모드에선 실제로 어떻게 됐는지도 같이 보여준다
    d = g_f[show_cols].copy()
    for c in ["PREV_Q_SALES", "THSMON_SELNG_AMT", "NEXT_Q_SALES"]:
        d[c] = d[c].apply(fmt_won)
    st.dataframe(rename_kr(d), hide_index=True, width="stretch")
    st.caption(
        "이전/다음 분기 매출을 나란히 보면 급락·반등 같은 일시적 변동(아래 '주의할 점' "
        "참고)인지, 꾸준한 추세인지 바로 가늠할 수 있다. '다음 분기 매출'이 빈칸이면 "
        "그 분기가 아직 실측되지 않았다는 뜻(최신 분기를 기준분기로 골랐을 때)."
    )

    if g_split != "FUTURE":
        with st.expander("'예측성장 백분위'와 '실제 성장률(log)'을 같이 볼 때 주의할 점"):
            st.markdown(
                "- **두 컬럼은 단위가 다르다.** 예측성장 백분위는 0~100 사이 순위지만, "
                "실제 성장률(log)은 배율을 log로 표현한 절대값이라 범위 제한이 없다. "
                "숫자가 작아 보인다고 '덜 올랐다'는 뜻이 아니다 — 예를 들어 log값 3.66은 "
                "**e^3.66 ≈ 39배 성장**을 뜻하는, 실제로는 매우 극단적인 값이다.\n"
                "- **매출이 원래 규모 대비 비정상적으로 작아진 분기는 로그성장률이 과장되기 "
                "쉽다.** 최소 매출 기준선(월 100만원)은 넘겼어도, 평소 몇천만~몇억원 규모이던 "
                "상권×업종이 그 분기만 유독 매출이 급락했다면, 다음 분기 '정상화'만으로도 "
                "로그성장률이 수십 배로 튈 수 있다 — 진짜 사업 성장이 아니라 일시적 급락 후 "
                "반등(평균회귀)일 수 있으니, 예측성장 백분위가 극단적으로 높은데 현재매출 "
                "백분위도 극단적으로 낮은 행은 위 표의 **'이전 분기 매출'·'다음 분기 매출'을 "
                "같은 상권의 매출(분기)과 나란히 비교**해서 급락-반등 패턴은 아닌지 확인하는 "
                "게 안전하다."
            )

# ========================================================= 7. 가이드요약 ===
with tabs[6]:
    st.subheader("창업 가이드 요약")
    st.caption(
        "**사용법**: 사이드바에서 업종을 고르면(자치구는 선택사항) 이 탭이 Tab3(생존위험)·"
        "Tab4(포화도)·Tab6(성장예측)의 결과를 그 업종 기준으로 한 번에 겹쳐 보여준다. "
        "**이 목록은 '정답'이 아니라 '더 조사해볼 후보를 추린 1차 스크리닝 결과'다** — "
        "아래 순서대로 활용하는 걸 권장한다: ① 후보 목록·우선추천 여부 확인 → ② 관심 가는 "
        "상권을 선택 → ③ 그 상권과 조건이 비슷한 '벤치마킹 대상(이미 검증된 성공 사례)'과 "
        "비교하며 추가로 조사."
    )
    if selected_induty == "전체":
        st.info("종합 가이드를 보려면 사이드바에서 구체적인 업종을 선택하세요.")
    else:
        # 가이드 요약은 항상 "지금 기준"(최신분기, 진짜 예측)만 쓴다 — Tab6에서 과거
        # 분기를 골라놨어도 이 탭은 회고 검증용이 아니라 창업 가이드라서 영향받지 않음.
        growth = load_growth_all_quarters()
        g = growth[(growth["SPLIT"] == "FUTURE") & (growth["CANDIDATE_TYPE"] == "저평가-성장유망")
                   & (growth["SVC_INDUTY_CD_NM"] == selected_induty)]
        g = apply_signgu_filter(g)

        surv = load_survival_cells()[lambda d: d["SVC_INDUTY_CD_NM"] == selected_induty]
        sat = load_saturation_cells()[lambda d: d["SVC_INDUTY_CD_NM"] == selected_induty]

        guide = g.merge(surv[["TRDAR_CD", "QUADRANT", "RISK_PCTL_IN_INDUTY"]], on="TRDAR_CD", how="left")
        guide = guide.merge(sat[["TRDAR_CD", "OCEAN_CLASS", "SATURATION_PCTL"]], on="TRDAR_CD", how="left")
        guide["우선추천"] = (
            (~guide["QUADRANT"].isin(["저매출-고위험(이중위험)", "고매출-고위험(불안정)"]))
            & (guide["OCEAN_CLASS"] != "레드오션(과포화)")
        )
        guide = guide.sort_values(["우선추천", "PRED_GROWTH_PCTL_IN_INDUTY"], ascending=[False, False])

        st.markdown(
            f"**'{selected_induty}'** 업종에서 저평가-성장유망 후보 **{len(guide):,}개** 발굴. "
            f"그중 생존위험이 낮고(이중위험/불안정 제외) 레드오션이 아닌 **'우선추천'은 "
            f"{int(guide['우선추천'].sum()):,}개**."
        )
        with st.expander("이 숫자를 어떻게 해석해야 하는지"):
            st.markdown(
                "- **'저평가-성장유망 후보'는 Tab6(성장 가능성 추천)의 최신 분기(FUTURE, 아직 "
                "정답을 확인할 수 없는 순수 예측) 결과를 이 업종으로만 필터링한 것과 완전히 "
                "동일하다.** Tab6에서 확인했듯, 전체 후보의 82.3%는 직전 분기보다 매출이 "
                "급락한 셀이었고 54.3%는 '급락 후 다음 분기 반등'하는 패턴이었다 — 즉 이 "
                "목록에도 '진짜 뜨는 곳'뿐 아니라 '일시적으로 훅 떨어졌다가 되돌아오는 곳'이 "
                "상당수 섞여 있을 수 있다.\n"
                "- **'우선추천'은 성장 예측이 맞다고 검증해주는 게 아니다.** 성장예측·생존위험·"
                "포화도는 서로 다른 데이터로 각자 독립적으로 계산된 지표라, 우선추천은 그중 "
                "생존위험·포화도 두 축에서 '적어도 나빠 보이진 않는다'는 교차 확인일 뿐이다. "
                "셋이 같은 방향을 가리킨다고 해서 성공을 보장하지 않는다.\n"
                "- 그래서 이 목록은 **'여기 하면 된다'가 아니라 '이 후보들부터 더 조사해보라'는 "
                "출발점**으로 쓰는 게 맞다. 상권을 하나 골라 아래 벤치마킹 대상과 비교해보고, "
                "필요하면 Tab3·Tab4·Tab6에서 그 상권을 직접 찾아 원본 지표(최근 폐업률, 포화도 "
                "백분위, 이전/다음 분기 매출 등)까지 확인하는 걸 권장한다."
            )

        show = guide.head(15).copy()
        show["매출"] = show["THSMON_SELNG_AMT"].apply(fmt_won)
        show["우선추천"] = show["우선추천"].map({True: "★ 우선추천", False: "-"})
        st.dataframe(
            rename_kr(show[["TRDAR_CD_NM", "SIGNGU_CD_NM", "매출", "PRED_GROWTH_PCTL_IN_INDUTY",
                             "QUADRANT", "OCEAN_CLASS", "우선추천"]]),
            hide_index=True, width="stretch",
        )

        if len(guide):
            picked = st.selectbox("상권을 선택하면 벤치마킹 대상도 함께 보여줍니다", ["(선택 안 함)"] + guide["TRDAR_CD_NM"].tolist())
            if picked != "(선택 안 함)":
                row = guide[guide["TRDAR_CD_NM"] == picked].iloc[0]
                matches = load_benchmark_matches()
                m = matches[(matches["SVC_INDUTY_CD_NM"] == selected_induty) & (matches["TRDAR_CD_NM"] == picked)]
                st.markdown(f"#### {picked} ({row['SIGNGU_CD_NM']}) 요약")
                badges = " ".join([
                    theme.status_badge(f"생존위험: {row['QUADRANT']}",
                                        "critical" if "이중위험" in str(row["QUADRANT"])
                                        else "warning" if "불안정" in str(row["QUADRANT"]) else "good"),
                    theme.status_badge(f"포화도: {row['OCEAN_CLASS']}",
                                        "critical" if row["OCEAN_CLASS"] == "레드오션(과포화)"
                                        else "good" if "블루오션" in str(row["OCEAN_CLASS"]) else "warning"),
                    theme.status_badge(f"예측성장 백분위 {row['PRED_GROWTH_PCTL_IN_INDUTY']:.0f}", "good"),
                ])
                st.markdown(badges, unsafe_allow_html=True)
                if len(m):
                    st.markdown("**벤치마킹 대상(조건 비슷 + 이미 검증된 성공 사례)**")
                    st.dataframe(rename_kr(m[["BENCHMARK_TRDAR_CD_NM", "BENCHMARK_SIGNGU_CD_NM", "FEATURE_DISTANCE",
                                              "SALES_PREMIUM_RATIO"]]), hide_index=True, width="stretch")
                else:
                    st.caption("이 상권은 이미 매출 상위 30%(벤치마킹 풀 소속)이거나 매칭 결과가 없습니다.")

    with st.expander("이 대시보드가 이렇게 설계된 근거 (방법론)"):
        st.caption(
            "SHAP Interaction Values + Friedman's H-statistic으로 발굴하고, 상권 고정효과·"
            "계절성을 통제한 뒤에도(교란통제) 남는지까지 확인한 4개 조합 — 이 대시보드가 "
            "경쟁강도·프랜차이즈·상권유형 같은 특성을 여러 탭에서 반복해서 다루는 이유다."
        )
        headline_df = pd.DataFrame(CONFIRMED_HEADLINE_PAIRS, columns=["조합", "H-statistic(교란통제 전 -> 후)", "판정"])
        st.dataframe(headline_df, hide_index=True, width="stretch")

        st.caption(
            "업종을 넘나드는 공통 요인(61개 업종 횡단 집계, 최신분기 기준) — 특정 업종 하나가 "
            "아니라 업종 대부분에서 Top/Bottom을 가르는 특성이 무엇인지 본 결과."
        )
        common = load_common_factors().head(10).copy()
        common["feature"] = common["feature"].map(flabel)
        st.dataframe(rename_kr(common), hide_index=True, width="stretch")
        st.caption("강하게 갈린 업종 수: 61개 업종 중 이 요인의 |표준화효과크기| >= 0.5로 "
                   "Top/Bottom을 가른 업종 수.")
