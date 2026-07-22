"""
새 기획서(new_상권분석_기획서.md) 2장 5단계 — 업종 포화도 분석 (레드/블루오션).

방법: 업종별 "수요 대비 공급" 비율은 이미 feature_engineering.py가
STOR_PER_1K_FLPOP(유동인구 1천명당 점포수)로 만들어 두었다 — 분자가 공급(점포수),
분모가 수요 프록시(유동인구)라 그 자체로 포화도 지표. 다만 업종마다 원래 밀도
수준이 다르므로(예: 편의점은 원래 밀도가 높고 안경원은 원래 낮음) 절대값이 아니라
"같은 업종 내 백분위"로 과포화 여부를 판단한다.

**데이터 한계**: 이 패널은 매출(selng)을 기준 테이블로 조인했기 때문에, 애초에
그 상권에 그 업종이 "존재하고 매출이 잡힌" 조합만 행으로 존재한다. 즉 "그 업종이
아예 진출한 적 없는 상권"은 데이터에 없어서 진짜 의미의 백지시장(zero-presence
whitespace)은 이 방법으로 찾을 수 없다 — 여기서 "블루오션"은 "이미 진출 사례는
있지만 상대적으로 공급밀도가 낮고 수요는 받쳐주는 상권"을 뜻한다.

절차
----
1. 최근 4개 분기 평균으로 상권x업종 셀의 공급밀도(STOR_PER_1K_FLPOP)·순증가율
   (NET_ENTRY_RATE)·수요흡인력(SALES_PER_FLPOP, 참고용) 등을 집계.
2. 업종 내 백분위로 SATURATION_PCTL(포화도, 0=가장 여유 ~ 100=가장 과포화) 계산.
3. 레드오션 = 포화도 상위 20% / 블루오션 후보 = 포화도 하위 20%이면서
   유동인구·매출흡인력이 업종 내 중앙값 이상(수요가 없는 죽은 상권 배제).

사용법:
    python scripts/saturation_analysis.py
"""

import sys
from pathlib import Path

import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
OUT_DIR = ROOT / "data" / "saturation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RECENT_N_QUARTERS = 4
MIN_QUARTERS_OBSERVED = 2
MIN_DISTRICTS_PER_INDUTY = 20
RED_OCEAN_PCTL = 80    # 포화도 백분위 이 값 이상 -> 레드오션
BLUE_OCEAN_PCTL = 20   # 포화도 백분위 이 값 이하 -> 블루오션 후보(수요 조건 통과 시)


def build_cell_stats(df: pd.DataFrame) -> pd.DataFrame:
    quarters_sorted = sorted(df["STDR_YYQU_CD"].unique())
    recent_quarters = set(quarters_sorted[-RECENT_N_QUARTERS:])
    df_recent = df[df["STDR_YYQU_CD"].isin(recent_quarters)]

    rows = []
    group_cols = ["TRDAR_CD", "SVC_INDUTY_CD"]
    for (trdar_cd, induty_cd), g in df_recent.groupby(group_cols, sort=False):
        if len(g) < MIN_QUARTERS_OBSERVED:
            continue
        base = g.iloc[-1]
        rows.append({
            "TRDAR_CD": trdar_cd, "SVC_INDUTY_CD": induty_cd,
            "TRDAR_CD_NM": base["TRDAR_CD_NM"], "SVC_INDUTY_CD_NM": base["SVC_INDUTY_CD_NM"],
            "SIGNGU_CD_NM": base["SIGNGU_CD_NM"], "TRDAR_SE_CD_NM": base["TRDAR_SE_CD_NM"],
            "N_QUARTERS_OBSERVED": len(g),
            "AVG_STOR_PER_1K_FLPOP": g["STOR_PER_1K_FLPOP"].mean(),
            "AVG_SIMILR_INDUTY_STOR_CO": g["SIMILR_INDUTY_STOR_CO"].mean(),
            "AVG_NET_ENTRY_RATE": g["NET_ENTRY_RATE"].mean(),
            "AVG_SALES_PER_FLPOP": g["SALES_PER_FLPOP"].mean(),
            "AVG_TOT_FLPOP_CO": g["TOT_FLPOP_CO"].mean(),
            "AVG_SALES": g["THSMON_SELNG_AMT"].mean(),
        })
    return pd.DataFrame(rows)


def add_within_industry_percentiles_and_classify(cells: pd.DataFrame) -> pd.DataFrame:
    induty_counts = cells["SVC_INDUTY_CD_NM"].value_counts()
    valid = induty_counts[induty_counts >= MIN_DISTRICTS_PER_INDUTY].index
    cells = cells[cells["SVC_INDUTY_CD_NM"].isin(valid)].copy()

    g = cells.groupby("SVC_INDUTY_CD_NM")
    cells["SATURATION_PCTL"] = g["AVG_STOR_PER_1K_FLPOP"].rank(pct=True) * 100
    cells["FLPOP_PCTL_IN_INDUTY"] = g["AVG_TOT_FLPOP_CO"].rank(pct=True) * 100
    cells["SALES_PER_FLPOP_PCTL_IN_INDUTY"] = g["AVG_SALES_PER_FLPOP"].rank(pct=True) * 100

    def classify(row):
        if row["SATURATION_PCTL"] >= RED_OCEAN_PCTL:
            return "레드오션(과포화)"
        if (row["SATURATION_PCTL"] <= BLUE_OCEAN_PCTL
                and row["FLPOP_PCTL_IN_INDUTY"] >= 50
                and row["SALES_PER_FLPOP_PCTL_IN_INDUTY"] >= 50):
            return "블루오션후보(저포화+수요확인)"
        if row["SATURATION_PCTL"] <= BLUE_OCEAN_PCTL:
            return "저포화-수요약함(주의)"
        return "보통"

    cells["OCEAN_CLASS"] = cells.apply(classify, axis=1)
    return cells


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다.")

    df = pd.read_parquet(PANEL_PATH, columns=[
        "TRDAR_CD", "TRDAR_CD_NM", "SVC_INDUTY_CD", "SVC_INDUTY_CD_NM",
        "SIGNGU_CD_NM", "TRDAR_SE_CD_NM", "STDR_YYQU_CD",
        "STOR_PER_1K_FLPOP", "SIMILR_INDUTY_STOR_CO", "NET_ENTRY_RATE",
        "SALES_PER_FLPOP", "TOT_FLPOP_CO", "THSMON_SELNG_AMT",
    ])
    print(f"[read] panel_features: {len(df):,}행")

    cells = build_cell_stats(df)
    cells = add_within_industry_percentiles_and_classify(cells)
    print(f"[집계] 상권x업종 셀 {len(cells):,}개 (최근 {RECENT_N_QUARTERS}개 분기 평균 기준)")

    cells.to_csv(OUT_DIR / "saturation_cells.csv", index=False, encoding="utf-8-sig")

    print("\n[오션 분류 분포]")
    print(cells["OCEAN_CLASS"].value_counts().to_string())

    print("\n[블루오션후보 Top10 — 포화도 낮으면서 수요도 확인된 상권]")
    blue = cells[cells["OCEAN_CLASS"] == "블루오션후보(저포화+수요확인)"].sort_values(
        "SATURATION_PCTL").head(10)
    print(blue[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM",
                "SATURATION_PCTL", "AVG_TOT_FLPOP_CO", "AVG_SALES_PER_FLPOP"]].to_string(index=False))

    print("\n[레드오션 Top10 — 포화도 가장 높은 상권]")
    red = cells[cells["OCEAN_CLASS"] == "레드오션(과포화)"].sort_values(
        "SATURATION_PCTL", ascending=False).head(10)
    print(red[["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM",
               "SATURATION_PCTL", "AVG_NET_ENTRY_RATE"]].to_string(index=False))

    # 업종 자체가 전국적으로 레드/블루에 가까운지 (업종 단위 요약)
    induty_summary = (
        cells.groupby("SVC_INDUTY_CD_NM")
        .agg(n_districts=("TRDAR_CD", "nunique"),
             n_red=("OCEAN_CLASS", lambda s: (s == "레드오션(과포화)").sum()),
             n_blue=("OCEAN_CLASS", lambda s: (s == "블루오션후보(저포화+수요확인)").sum()),
             median_stor_per_1k_flpop=("AVG_STOR_PER_1K_FLPOP", "median"))
        .reset_index()
        .sort_values("median_stor_per_1k_flpop", ascending=False)
    )
    induty_summary.to_csv(OUT_DIR / "saturation_by_induty_summary.csv", index=False, encoding="utf-8-sig")

    print("\n[업종 자체가 전국적으로 밀도 높은 순 Top5 — '어딜 가나 레드오션'인 업종]")
    print(induty_summary.head(5).to_string(index=False))

    print(f"\n저장 완료 -> {OUT_DIR}")
    print("  - saturation_cells.csv             : 상권x업종 셀별 포화도·오션분류 전체")
    print("  - saturation_by_induty_summary.csv : 업종별 레드/블루오션 상권 수 요약")


if __name__ == "__main__":
    main()
