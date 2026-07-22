"""
새 기획서(new_상권분석_기획서.md) 2장 6단계 — 상권 유사도 클러스터링(벤치마킹 매칭).

기존 `feature_engineering.py`의 KMeans 클러스터링(TRDAR_CLUSTER, k=3)은 상권을
"청년/야간형·직장인형·고령/주거형" 3가지 큰 유형으로 나누는 용도라 뭉뚱그린 분류일
뿐, "이 상권과 제일 비슷하면서 이미 잘 되는 곳이 어디냐"는 질문엔 못 답한다.
이 스크립트는 그 위에 업종별 최근접이웃(nearest-neighbor) 매칭을 얹는다.

방법
----
1. 업종을 고정하고(같은 업종끼리만 비교 — 카페와 세탁소를 같은 잣대로 비교하면
   무의미), 그 업종이 있는 상권들을 "매출과 무관한" 특성(유동인구 구성비, 상권유형,
   상권 클러스터, 집객시설 밀도, 경쟁강도·프랜차이즈비중 등)으로 표준화한 벡터로
   표현한다. 매출 관련 컬럼은 넣지 않는다 — "특성이 비슷한 곳"을 찾는 게 목적이지
   "매출이 비슷한 곳"을 찾는 게 아니기 때문(넣으면 순환논리가 됨).
2. 그 업종 내에서 매출 상위 30%(성공사례 풀)를 성공 벤치마크 후보로 정의한다.
3. 나머지 상권(하위 70%) 각각에 대해, 성공사례 풀 안에서 특성이 가장 가까운
   이웃 K개를 찾아 "이 상권과 조건은 비슷한데 이미 검증된 성공 사례"로 매칭한다.

사용법:
    python scripts/similarity_matching.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
OUT_DIR = ROOT / "data" / "similarity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RECENT_N_QUARTERS = 4
MIN_DISTRICTS_PER_INDUTY = 20
SUCCESS_PCTL_THRESHOLD = 70   # 이 업종 내 매출 상위 30% -> 벤치마킹 성공사례 풀
K_NEIGHBORS = 3

# 매출과 무관한 "상권 특성"만 사용 (순환논리 방지 — 2026-07-17 결정과 동일 원칙)
POPULATION_FEATURES = [
    "TOT_FLPOP_CO", "PCT_ML_FLPOP",
    "PCT_AGRDE_10_FLPOP", "PCT_AGRDE_20_FLPOP", "PCT_AGRDE_30_FLPOP",
    "PCT_AGRDE_40_FLPOP", "PCT_AGRDE_50_FLPOP", "PCT_AGRDE_60_ABOVE_FLPOP",
    "PCT_TMZON_17_21_FLPOP", "PCT_TMZON_21_24_FLPOP", "FLPOP_WKEND_RATIO",
]
FACILITY_FEATURES = ["FCLTY_DENSITY", "VIATR_FCLTY_CO", "SUBWAY_STATN_CO", "BUS_STTN_CO"]
COMPETITION_FEATURES = ["SIMILR_INDUTY_STOR_CO", "FRC_RATIO", "STOR_PER_1K_FLPOP", "NET_ENTRY_RATE"]
NUMERIC_SIM_FEATURES = POPULATION_FEATURES + FACILITY_FEATURES + COMPETITION_FEATURES
LOG1P_FEATURES = {"TOT_FLPOP_CO", "SIMILR_INDUTY_STOR_CO", "VIATR_FCLTY_CO"}  # 규모 왜도 완화
CATEGORICAL_SIM_FEATURES = ["TRDAR_SE_CD_NM", "TRDAR_CLUSTER"]


def build_cell_stats(df: pd.DataFrame) -> pd.DataFrame:
    quarters_sorted = sorted(df["STDR_YYQU_CD"].unique())
    recent_quarters = set(quarters_sorted[-RECENT_N_QUARTERS:])
    df_recent = df[df["STDR_YYQU_CD"].isin(recent_quarters)]

    rows = []
    for (trdar_cd, induty_cd), g in df_recent.groupby(["TRDAR_CD", "SVC_INDUTY_CD"], sort=False):
        base = g.iloc[-1]
        row = {
            "TRDAR_CD": trdar_cd, "SVC_INDUTY_CD": induty_cd,
            "TRDAR_CD_NM": base["TRDAR_CD_NM"], "SVC_INDUTY_CD_NM": base["SVC_INDUTY_CD_NM"],
            "SIGNGU_CD_NM": base["SIGNGU_CD_NM"], "TRDAR_SE_CD_NM": base["TRDAR_SE_CD_NM"],
            "TRDAR_CLUSTER": base["TRDAR_CLUSTER"],
            "AVG_SALES": g["THSMON_SELNG_AMT"].mean(),
        }
        for c in NUMERIC_SIM_FEATURES:
            row[c] = g[c].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def match_industry(subset: pd.DataFrame, k: int = K_NEIGHBORS) -> pd.DataFrame:
    subset = subset.copy()
    subset["SALES_PCTL_IN_INDUTY"] = subset["AVG_SALES"].rank(pct=True) * 100

    num = subset[NUMERIC_SIM_FEATURES].copy()
    for c in LOG1P_FEATURES:
        num[c] = np.log1p(num[c].clip(lower=0))
    num = num.fillna(num.median())
    cat = pd.get_dummies(subset[CATEGORICAL_SIM_FEATURES].astype(str), prefix=CATEGORICAL_SIM_FEATURES)
    X = pd.concat([num, cat], axis=1)
    X_scaled = StandardScaler().fit_transform(X)

    success_mask = (subset["SALES_PCTL_IN_INDUTY"] >= SUCCESS_PCTL_THRESHOLD).to_numpy()
    if success_mask.sum() < 1 or (~success_mask).sum() < 1:
        return pd.DataFrame()

    k_eff = min(k, int(success_mask.sum()))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nn.fit(X_scaled[success_mask])
    distances, indices = nn.kneighbors(X_scaled[~success_mask])

    success_df = subset[success_mask].reset_index(drop=True)
    candidate_df = subset[~success_mask].reset_index(drop=True)

    rows = []
    for cand_i in range(len(candidate_df)):
        cand = candidate_df.iloc[cand_i]
        for rank, (dist, bench_i) in enumerate(zip(distances[cand_i], indices[cand_i]), start=1):
            bench = success_df.iloc[bench_i]
            rows.append({
                "SVC_INDUTY_CD": cand["SVC_INDUTY_CD"], "SVC_INDUTY_CD_NM": cand["SVC_INDUTY_CD_NM"],
                "TRDAR_CD": cand["TRDAR_CD"], "TRDAR_CD_NM": cand["TRDAR_CD_NM"],
                "SIGNGU_CD_NM": cand["SIGNGU_CD_NM"],
                "CANDIDATE_SALES_PCTL": cand["SALES_PCTL_IN_INDUTY"],
                "CANDIDATE_AVG_SALES": cand["AVG_SALES"],
                "RANK": rank,
                "BENCHMARK_TRDAR_CD": bench["TRDAR_CD"], "BENCHMARK_TRDAR_CD_NM": bench["TRDAR_CD_NM"],
                "BENCHMARK_SIGNGU_CD_NM": bench["SIGNGU_CD_NM"],
                "BENCHMARK_AVG_SALES": bench["AVG_SALES"],
                "FEATURE_DISTANCE": dist,
                "SALES_PREMIUM_RATIO": (bench["AVG_SALES"] / cand["AVG_SALES"]
                                         if cand["AVG_SALES"] > 0 else np.nan),
            })
    return pd.DataFrame(rows)


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다.")

    df = pd.read_parquet(PANEL_PATH, columns=[
        "TRDAR_CD", "TRDAR_CD_NM", "SVC_INDUTY_CD", "SVC_INDUTY_CD_NM",
        "SIGNGU_CD_NM", "TRDAR_SE_CD_NM", "TRDAR_CLUSTER", "STDR_YYQU_CD",
        "THSMON_SELNG_AMT",
    ] + NUMERIC_SIM_FEATURES)
    print(f"[read] panel_features: {len(df):,}행")

    cells = build_cell_stats(df)
    print(f"[집계] 상권x업종 셀 {len(cells):,}개 (최근 {RECENT_N_QUARTERS}개 분기 평균 기준)")

    induty_counts = cells["SVC_INDUTY_CD_NM"].value_counts()
    valid_indutys = induty_counts[induty_counts >= MIN_DISTRICTS_PER_INDUTY].index.tolist()
    print(f"[매칭 대상] {len(valid_indutys)}개 업종 (상권 수 {MIN_DISTRICTS_PER_INDUTY}개 미만 "
          f"{len(induty_counts) - len(valid_indutys)}개 제외)")

    all_matches = []
    for induty in valid_indutys:
        subset = cells[cells["SVC_INDUTY_CD_NM"] == induty]
        matched = match_industry(subset)
        if len(matched):
            all_matches.append(matched)

    matches = pd.concat(all_matches, ignore_index=True)
    matches.to_csv(OUT_DIR / "benchmark_matches.csv", index=False, encoding="utf-8-sig")
    print(f"\n[매칭 결과] {matches['TRDAR_CD'].nunique():,}개 상권x업종에 대해 "
          f"평균 {matches.groupby(['TRDAR_CD','SVC_INDUTY_CD'])['RANK'].count().mean():.1f}개 벤치마크 매칭")

    print("\n[예시: 커피-음료 업종의 매칭 결과 일부]")
    example = matches[matches["SVC_INDUTY_CD_NM"] == "커피-음료"].sort_values(
        ["CANDIDATE_SALES_PCTL", "RANK"]).head(6)
    print(example[["TRDAR_CD_NM", "CANDIDATE_SALES_PCTL", "RANK", "BENCHMARK_TRDAR_CD_NM",
                   "FEATURE_DISTANCE", "SALES_PREMIUM_RATIO"]].to_string(index=False))

    # 매출 프리미엄 배율은 후보 매출이 0에 가까운 극소수 셀에서 수백만 배까지
    # 치솟아 평균(mean)을 심하게 왜곡한다(확인: 중앙값 7.3배인데 평균은 238배,
    # 최댓값 373만배). 업종별 요약은 이상치에 강건한 중앙값(median)으로 낸다.
    summary = (
        matches.groupby("SVC_INDUTY_CD_NM")
        .agg(n_candidates=("TRDAR_CD", "nunique"),
             median_feature_distance=("FEATURE_DISTANCE", "median"),
             median_sales_premium=("SALES_PREMIUM_RATIO", "median"))
        .reset_index().sort_values("median_sales_premium", ascending=False)
    )
    summary.to_csv(OUT_DIR / "benchmark_match_summary_by_induty.csv", index=False, encoding="utf-8-sig")

    print("\n[업종별 매칭 요약 — 매출 프리미엄(벤치마크/후보 배율, 중앙값) 큰 순 Top5]")
    print(summary.head(5).to_string(index=False))

    print(f"\n저장 완료 -> {OUT_DIR}")
    print("  - benchmark_matches.csv                : 후보 상권x업종별 Top-K 벤치마크 매칭 전체")
    print("  - benchmark_match_summary_by_induty.csv : 업종별 매칭 요약(평균 거리·매출 프리미엄)")


if __name__ == "__main__":
    main()
