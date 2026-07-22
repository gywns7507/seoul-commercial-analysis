"""
새 기획서(new_상권분석_기획서.md) 2장 4단계 — 생존·폐업 위험 분석.

**데이터 한계 및 방법론적 결정**: 기획서는 "이 업종이 이 상권에서 평균 몇 개월 후
폐업 위험이 급증하는지"를 원했지만, 수집된 stor.csv(점포 테이블)에는 개별 점포의
개업일/업력(나이) 컬럼이 없다 — 있는 건 상권x업종x분기 단위의 집계된 개업률
(OPBIZ_RT)·폐업률(CLSBIZ_RT)·점포수(STOR_CO)뿐. 개별 점포를 추적할 ID가 없어
Kaplan-Meier류의 진짜 생존곡선(개업 후 n개월째 생존확률)은 이 데이터로 만들 수 없다.

대신 21개 분기(2021Q1~2026Q1) 전체 시계열에서 상권x업종 셀 단위로 "폐업압력"을
집계해 대리 지표를 만든다: 최근 폐업률 수준 + 폐업률이 시간이 갈수록 오르는지
내리는지의 추세. 매출은 높지만 폐업압력이 큰 상권(불안정)과, 매출은 낮지만
폐업압력이 낮은 상권(안정적 저평가)을 가르는 것이 기획서 취지의 핵심이므로,
"개월 단위 생존곡선"이 아니라 "위험 사분면"으로 그 취지를 구현한다.

절차
----
1. 상권x업종 셀 단위로 21개 분기 전체를 모아 관측 분기 수가 충분한 셀만 사용.
2. 최근 4개 분기 평균 폐업률(RECENT_CLSBIZ_RT)과, 21개 분기 전체에 걸친
   폐업률 추세(CLSBIZ_TREND, 선형회귀 기울기)로 위험지수(RISK_SCORE)를 만든다.
   업종마다 원래 폐업률 수준이 다르므로(예: 음식점업은 원래 회전이 빠름),
   위험지수·매출 모두 "같은 업종 내 백분위"로 정규화해 공정하게 비교한다.
3. 업종 내 매출 백분위 x 위험 백분위로 2x2(+중간) 사분면을 만들어
   "고매출·고위험"(화려하지만 불안정) vs "저매출·저위험"(저평가·안정) 등을 구분.

사용법:
    python scripts/survival_risk_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
OUT_DIR = ROOT / "data" / "survival"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RECENT_N_QUARTERS = 4          # "최근" 폐업률 평균을 낼 분기 수
MIN_QUARTERS_OBSERVED = 8      # 셀(상권x업종)이 유효하려면 필요한 최소 관측 분기 수 (전체 21개 중)
MIN_DISTRICTS_PER_INDUTY = 20  # 업종 내 백분위가 의미 있으려면 필요한 최소 상권 수


def linreg_slope(y: np.ndarray, x: np.ndarray) -> float:
    if len(y) < 3 or np.all(x == x[0]):
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def build_cell_stats(df: pd.DataFrame) -> pd.DataFrame:
    quarters_sorted = sorted(df["STDR_YYQU_CD"].unique())
    q_index = {q: i for i, q in enumerate(quarters_sorted)}
    recent_quarters = set(quarters_sorted[-RECENT_N_QUARTERS:])
    df = df.assign(_Q_IDX=df["STDR_YYQU_CD"].map(q_index))

    rows = []
    group_cols = ["TRDAR_CD", "SVC_INDUTY_CD"]
    for (trdar_cd, induty_cd), g in df.groupby(group_cols, sort=False):
        n_obs = len(g)
        if n_obs < MIN_QUARTERS_OBSERVED:
            continue
        g_recent = g[g["STDR_YYQU_CD"].isin(recent_quarters)]
        base = g.iloc[-1]  # 가장 최근 관측 행 (이름/상권유형 등 참조용)
        rows.append({
            "TRDAR_CD": trdar_cd, "SVC_INDUTY_CD": induty_cd,
            "TRDAR_CD_NM": base["TRDAR_CD_NM"], "SVC_INDUTY_CD_NM": base["SVC_INDUTY_CD_NM"],
            "SIGNGU_CD_NM": base["SIGNGU_CD_NM"], "TRDAR_SE_CD_NM": base["TRDAR_SE_CD_NM"],
            "N_QUARTERS_OBSERVED": n_obs,
            "RECENT_CLSBIZ_RT": g_recent["CLSBIZ_RT"].mean(),
            "RECENT_OPBIZ_RT": g_recent["OPBIZ_RT"].mean(),
            "CLSBIZ_TREND": linreg_slope(g["CLSBIZ_RT"].to_numpy(), g["_Q_IDX"].to_numpy()),
            "AVG_STOR_CO": g["STOR_CO"].mean(),
            "RECENT_SALES": g_recent["THSMON_SELNG_AMT"].mean(),
            "LATEST_SALES": base["THSMON_SELNG_AMT"],
        })
    return pd.DataFrame(rows)


def add_within_industry_percentiles(cells: pd.DataFrame) -> pd.DataFrame:
    induty_counts = cells["SVC_INDUTY_CD_NM"].value_counts()
    valid = induty_counts[induty_counts >= MIN_DISTRICTS_PER_INDUTY].index
    cells = cells[cells["SVC_INDUTY_CD_NM"].isin(valid)].copy()

    # 위험지수 = 최근 폐업률 + 상승 추세(악화 중이면 가산, 개선 중이면 0으로 취급)
    trend_penalty = cells["CLSBIZ_TREND"].clip(lower=0).fillna(0)
    cells["RISK_SCORE"] = cells["RECENT_CLSBIZ_RT"].fillna(0) + trend_penalty

    g = cells.groupby("SVC_INDUTY_CD_NM")
    cells["RISK_PCTL_IN_INDUTY"] = g["RISK_SCORE"].rank(pct=True) * 100
    cells["SALES_PCTL_IN_INDUTY"] = g["RECENT_SALES"].rank(pct=True) * 100
    return cells


def classify_quadrant(row) -> str:
    hi_sales = row["SALES_PCTL_IN_INDUTY"] >= 70
    lo_sales = row["SALES_PCTL_IN_INDUTY"] <= 30
    hi_risk = row["RISK_PCTL_IN_INDUTY"] >= 70
    lo_risk = row["RISK_PCTL_IN_INDUTY"] <= 30
    if hi_sales and hi_risk:
        return "고매출-고위험(불안정)"
    if hi_sales and lo_risk:
        return "고매출-저위험(우수안정)"
    if lo_sales and lo_risk:
        return "저매출-저위험(저평가안정)"
    if lo_sales and hi_risk:
        return "저매출-고위험(이중위험)"
    return "중간"


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다.")

    df = pd.read_parquet(PANEL_PATH, columns=[
        "TRDAR_CD", "TRDAR_CD_NM", "SVC_INDUTY_CD", "SVC_INDUTY_CD_NM",
        "SIGNGU_CD_NM", "TRDAR_SE_CD_NM", "STDR_YYQU_CD",
        "CLSBIZ_RT", "OPBIZ_RT", "STOR_CO", "THSMON_SELNG_AMT",
    ])
    print(f"[read] panel_features: {len(df):,}행")

    cells = build_cell_stats(df)
    print(f"[집계] 상권x업종 셀 {cells['N_QUARTERS_OBSERVED'].count():,}개 "
          f"(관측분기 {MIN_QUARTERS_OBSERVED}개 이상 기준)")

    cells = add_within_industry_percentiles(cells)
    cells["QUADRANT"] = cells.apply(classify_quadrant, axis=1)
    cells.to_csv(OUT_DIR / "survival_risk_cells.csv", index=False, encoding="utf-8-sig")

    print(f"\n[사분면 분포] (업종 내 백분위 기준, n={len(cells):,}셀)")
    print(cells["QUADRANT"].value_counts().to_string())

    print("\n[저매출-고위험(이중위험) 예시 Top10 — 최근 폐업률 기준]")
    risky = cells[cells["QUADRANT"] == "저매출-고위험(이중위험)"].sort_values(
        "RECENT_CLSBIZ_RT", ascending=False).head(10)
    print(risky[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM",
                 "RECENT_CLSBIZ_RT", "CLSBIZ_TREND", "RECENT_SALES"]].to_string(index=False))

    print("\n[고매출-고위험(불안정) 예시 Top10 — '화려하지만 불안정한' 조합]")
    unstable = cells[cells["QUADRANT"] == "고매출-고위험(불안정)"].sort_values(
        "RECENT_SALES", ascending=False).head(10)
    print(unstable[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM",
                    "RECENT_CLSBIZ_RT", "CLSBIZ_TREND", "RECENT_SALES"]].to_string(index=False))

    print("\n[저매출-저위험(저평가안정) 예시 Top10 — 벤치마킹 후보]")
    undervalued = cells[cells["QUADRANT"] == "저매출-저위험(저평가안정)"].sort_values(
        "RISK_PCTL_IN_INDUTY").head(10)
    print(undervalued[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM",
                       "RECENT_CLSBIZ_RT", "CLSBIZ_TREND", "RECENT_SALES"]].to_string(index=False))

    quadrant_summary = (
        cells.groupby(["SVC_INDUTY_CD_NM", "QUADRANT"]).size().unstack(fill_value=0)
    )
    quadrant_summary.to_csv(OUT_DIR / "survival_quadrant_by_induty.csv", encoding="utf-8-sig")

    print(f"\n저장 완료 -> {OUT_DIR}")
    print("  - survival_risk_cells.csv         : 상권x업종 셀별 위험지수·사분면 전체")
    print("  - survival_quadrant_by_induty.csv : 업종별 사분면 분포 요약")


if __name__ == "__main__":
    main()
