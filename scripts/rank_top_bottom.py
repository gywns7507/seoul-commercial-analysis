"""
새 기획서(new_상권분석_기획서.md) 2장 1~2단계 —
"Top10/Bottom10 상권 도출"과 "공통 요인 탐색"의 PoC 스크립트.

기존 Layer 2(discover_interactions.py)는 "모델의 SHAP 상호작용"을 전수 랭킹하는
방식이라 사람이 바로 읽기엔 추상적이다. 이 스크립트는 그와 별개로, 매출로 직접
줄을 세운 뒤 Top10/Bottom10을 "사람 눈으로" 대조하는 탐색적 근거자료를 만든다.
(Layer 2/3의 통계적 검증을 대체하는 게 아니라, 그 발견을 뒷받침하는 직관적 예시.)

절차
----
1. 최신 분기(기본값: 데이터의 마지막 분기, 2026Q1) 스냅샷을 기준으로 매출 순위화.
   - "전체" 랭킹: 업종 합산 매출로 상권 자체를 줄세움 (지역 선택 시나리오).
   - "업종별" 랭킹: 업종을 고정하고 그 안에서 상권을 줄세움 (업종 선택 시나리오).
     표본이 너무 적은 업종(상권 수 < MIN_DISTRICTS_PER_INDUTY)은 제외.
2. 각 Top10/Bottom10 쌍에 대해 인구구성·경쟁강도·프랜차이즈밀도·시설밀도 등
   특성 평균을 대조하고, 분기 전체 분포 기준 표준화 효과크기(Cohen's d 유사)를 계산.
3. 업종별로 반복해서 "표준화 효과크기가 큰" 특성이 몇 개 업종에서 공통으로
   나타나는지 집계 -> "공통 요인" 후보 랭킹.

사용법:
    python scripts/rank_top_bottom.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_dictionary import with_friendly_values  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
OUT_DIR = ROOT / "data" / "rankings"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N = 10

# 업종별 랭킹에서 "상권 수가 너무 적어 Top10/Bottom10이 사실상 겹치는" 업종은
# 제외. discover_interactions.py의 MIN_INDUTY_SAMPLE_N(=100, 전체 분기 누적
# 행 수 기준)과는 granularity가 다름 — 여기는 "그 분기 한 시점"의 상권 수 기준.
MIN_DISTRICTS_PER_INDUTY = 2 * TOP_N

# 유동인구 구성 (상권 단위 — 업종과 무관하게 같은 분기·상권이면 동일값)
POPULATION_FEATURES = [
    "TOT_FLPOP_CO", "PCT_ML_FLPOP",
    "PCT_AGRDE_10_FLPOP", "PCT_AGRDE_20_FLPOP", "PCT_AGRDE_30_FLPOP",
    "PCT_AGRDE_40_FLPOP", "PCT_AGRDE_50_FLPOP", "PCT_AGRDE_60_ABOVE_FLPOP",
    "PCT_TMZON_17_21_FLPOP", "PCT_TMZON_21_24_FLPOP", "FLPOP_WKEND_RATIO",
]
# 집객시설 밀도 (상권 단위)
FACILITY_FEATURES = ["FCLTY_DENSITY", "VIATR_FCLTY_CO", "SUBWAY_STATN_CO", "BUS_STTN_CO"]
# 경쟁·업종 환경 (업종 단위 — 업종별로 값이 다름)
# SALES_PER_STORE/SALES_PER_FLPOP는 넣지 않는다 — 2026-07-14 결정에서 이미
# "타겟(매출)에서 직접 계산된 컬럼"으로 분류돼 Layer1 모델 입력에서도 제외됨.
# 매출로 줄세운 Top/Bottom을 그 매출에서 파생된 값으로 다시 설명하면 순환논리.
COMPETITION_FEATURES = [
    "SIMILR_INDUTY_STOR_CO", "STOR_CO", "FRC_STOR_CO", "FRC_RATIO",
    "COMPETITION_SHARE", "NET_ENTRY_RATE", "OPBIZ_RT", "CLSBIZ_RT",
    "STOR_PER_1K_FLPOP",
]
NUMERIC_FEATURES = POPULATION_FEATURES + FACILITY_FEATURES + COMPETITION_FEATURES
CATEGORICAL_FEATURES = ["TRDAR_SE_CD_NM", "TRDAR_CLUSTER", "SIGNGU_CD_NM"]

# 공통요인 랭킹에서 "이 정도면 갈린다"고 볼 표준화 효과크기 임계값
COMMON_FACTOR_D_THRESHOLD = 0.5

# 컬럼 코드 -> 한글 라벨(flabel), 코드값 -> 한글 이름(with_friendly_values)은
# data/data_dictionary*.csv를 공통 진실 공급원으로 쓴다(2026-07-18 결정) — 이
# 스크립트에서 더 하드코딩하지 않고 data_dictionary.py에서 그대로 가져온다.


def numeric_contrast(top_df: pd.DataFrame, bottom_df: pd.DataFrame,
                      population_df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Top vs Bottom 평균 차이 + 분기 전체 분포 기준 표준화 효과크기(Cohen's d 유사).
    population_df는 효과크기의 분모(표준편차)를 재는 기준 모집단(보통 그 분기
    전체 또는 그 업종 전체)이지 top/bottom 자체가 아니다 — 표본이 10건뿐인
    top/bottom의 표준편차로 나누면 극단적으로 부풀려지기 때문."""
    rows = []
    for col in cols:
        if col not in top_df.columns:
            continue
        t_mean = top_df[col].mean()
        b_mean = bottom_df[col].mean()
        pooled_std = population_df[col].std(ddof=1)
        diff = t_mean - b_mean
        d = diff / pooled_std if pooled_std and not np.isnan(pooled_std) and pooled_std > 0 else np.nan
        rows.append({
            "feature": col, "top_mean": t_mean, "bottom_mean": b_mean,
            "diff": diff, "std_effect_size": d,
        })
    out = pd.DataFrame(rows)
    return out.reindex(out["std_effect_size"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def categorical_contrast(top_df: pd.DataFrame, bottom_df: pd.DataFrame, col: str) -> dict:
    top_top1 = top_df[col].value_counts()
    bot_top1 = bottom_df[col].value_counts()
    return {
        "feature": col,
        "top_dominant": f"{top_top1.index[0]} ({top_top1.iloc[0]}/{len(top_df)})" if len(top_top1) else "-",
        "bottom_dominant": f"{bot_top1.index[0]} ({bot_top1.iloc[0]}/{len(bottom_df)})" if len(bot_top1) else "-",
    }


def build_overall_ranking(df_slice: pd.DataFrame) -> pd.DataFrame:
    """업종 합산 매출로 상권 자체를 줄세운다 (지역 선택 시나리오).

    df_slice는 분기 한 장(스냅샷)일 수도, 21개 분기 전부(전체기간 평균)일 수도
    있다 — 둘 다 이 함수 하나로 처리한다. 분기 수(n_q)로 나눈 "분기당 평균
    매출"을 쓰고, 유동인구·시설 컬럼도 first() 대신 mean()을 쓰기 때문에:
    df_slice가 분기 하나뿐이면 n_q=1이라 기존과 완전히 같은 값이 나오고,
    21개 분기를 다 넣으면 "그 기간 평균"이 자연스럽게 나온다.
    업종별로 갈리는 경쟁 컬럼은 업종 매출 비중으로 가중평균, 지배 업종(매출
    1위 분기·업종)은 참고용으로 표시."""
    def agg_district(g: pd.DataFrame) -> pd.Series:
        w = g["THSMON_SELNG_AMT"].clip(lower=0)
        w_sum = w.sum()
        weighted = {}
        for col in COMPETITION_FEATURES:
            if w_sum > 0 and g[col].notna().any():
                weighted[col] = np.average(g[col].fillna(0), weights=w)
            else:
                weighted[col] = g[col].mean()
        n_q = g["STDR_YYQU_CD"].nunique()
        top_induty = g.loc[g["THSMON_SELNG_AMT"].idxmax(), "SVC_INDUTY_CD_NM"]
        base = g.iloc[0]
        out = {
            "TRDAR_CD_NM": base["TRDAR_CD_NM"], "SIGNGU_CD_NM": base["SIGNGU_CD_NM"],
            "ADSTRD_CD_NM": base["ADSTRD_CD_NM"], "TRDAR_SE_CD_NM": base["TRDAR_SE_CD_NM"],
            "TRDAR_CLUSTER": base["TRDAR_CLUSTER"],
            "THSMON_SELNG_AMT": g["THSMON_SELNG_AMT"].sum() / n_q,
            "N_INDUTY": g["SVC_INDUTY_CD_NM"].nunique(),
            "TOP_INDUTY_NM": top_induty,
        }
        for col in POPULATION_FEATURES + FACILITY_FEATURES:
            out[col] = g[col].mean()
        out.update(weighted)
        return pd.Series(out)

    agg = df_slice.groupby("TRDAR_CD").apply(agg_district, include_groups=False)
    return agg.reset_index()


def aggregate_across_quarters(df_slice: pd.DataFrame, group_col: str = "TRDAR_CD") -> pd.DataFrame:
    """업종별(단일 업종으로 이미 필터링된) 랭킹용 — 상권x업종x분기 행을 상권 하나당
    한 행으로 접는다. df_slice가 분기 하나뿐이면 평균이 그 값 그대로라 결과가
    똑같고, 여러 분기를 넣으면 "그 기간 평균"이 된다(build_overall_ranking과
    동일한 원칙). 상권유형·클러스터 등은 관측된 첫 분기 값을 대표값으로 쓴다."""
    identity_cols = ["TRDAR_CD_NM", "SIGNGU_CD_NM", "ADSTRD_CD_NM", "TRDAR_SE_CD_NM", "TRDAR_CLUSTER"]
    mean_cols = ["THSMON_SELNG_AMT"] + NUMERIC_FEATURES
    agg_spec = {c: "first" for c in identity_cols if c in df_slice.columns}
    agg_spec.update({c: "mean" for c in mean_cols if c in df_slice.columns})
    return df_slice.groupby(group_col, as_index=False).agg(agg_spec)


def rank_and_save(ranked: pd.DataFrame, label: str, sales_col: str = "THSMON_SELNG_AMT"):
    ranked = ranked.sort_values(sales_col, ascending=False).reset_index(drop=True)
    n = len(ranked)
    top_n = min(TOP_N, n // 2)
    top_df = ranked.head(top_n).copy()
    bottom_df = ranked.tail(top_n).copy()
    top_df["RANK_GROUP"], top_df["RANK"] = "TOP", range(1, top_n + 1)
    bottom_df["RANK_GROUP"], bottom_df["RANK"] = "BOTTOM", range(1, top_n + 1)

    numeric_c = numeric_contrast(top_df, bottom_df, ranked, NUMERIC_FEATURES)
    numeric_c.insert(0, "label", label)
    # 범주형 대조·저장 둘 다 상권클러스터 0/1/2 코드 대신 사람이 읽을 이름으로.
    top_df = with_friendly_values(top_df, "TRDAR_CLUSTER")
    bottom_df = with_friendly_values(bottom_df, "TRDAR_CLUSTER")
    cat_rows = [categorical_contrast(top_df, bottom_df, c) for c in CATEGORICAL_FEATURES]
    cat_c = pd.DataFrame(cat_rows)
    cat_c.insert(0, "label", label)

    combined_pairs = pd.concat([top_df, bottom_df], ignore_index=True)
    combined_pairs.insert(0, "label", label)

    # 전국(라벨 전체) 랭킹 원본도 그대로 보존 — 대시보드에서 자치구 등으로 추가
    # 필터링할 때, 이미 잘라낸 Top10/Bottom10이 아니라 그 자치구 안에서 다시
    # 순위를 매길 수 있으려면 잘리기 전 전체 목록이 필요하다.
    full_ranked = ranked.copy()
    full_ranked.insert(0, "label", label)
    return combined_pairs, numeric_c, cat_c, full_ranked


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다. build_panel.py/feature_engineering.py를 먼저 실행하세요.")

    df = pd.read_parquet(PANEL_PATH)
    latest_q = df["STDR_YYQU_CD"].max()
    df_q = df[df["STDR_YYQU_CD"] == latest_q].copy()
    print(f"[read] panel_features: {len(df):,}행 / 최신 분기 {latest_q} 스냅샷 {len(df_q):,}행 사용")

    # ---- 1) 전체 랭킹 (지역 선택 시나리오: 업종 무관, 상권 총매출) ----
    overall = build_overall_ranking(df_q)
    print(f"\n[전체 상권 랭킹] {len(overall)}개 상권 (분기 {latest_q}, 업종 합산 매출 기준)")
    pairs_o, numeric_o, cat_o, full_o = rank_and_save(overall, label="전체")

    print(f"  Top{TOP_N}: " + ", ".join(pairs_o[pairs_o.RANK_GROUP == 'TOP']['TRDAR_CD_NM'].tolist()))
    print(f"  Bottom{TOP_N}: " + ", ".join(pairs_o[pairs_o.RANK_GROUP == 'BOTTOM']['TRDAR_CD_NM'].tolist()))
    print("  [특성 대조 Top5 (표준화 효과크기 기준)]")
    print(numeric_o.head(5)[["feature", "top_mean", "bottom_mean", "std_effect_size"]].to_string(index=False))

    # ---- 2) 업종별 랭킹 (업종 선택 시나리오) ----
    induty_counts = df_q["SVC_INDUTY_CD_NM"].value_counts()
    valid_indutys = induty_counts[induty_counts >= MIN_DISTRICTS_PER_INDUTY].index.tolist()
    skipped = induty_counts[induty_counts < MIN_DISTRICTS_PER_INDUTY]
    print(f"\n[업종별 랭킹] {len(valid_indutys)}개 업종 대상 "
          f"(상권 수 {MIN_DISTRICTS_PER_INDUTY}개 미만 {len(skipped)}개 업종 제외)")

    all_pairs, all_numeric, all_cat, all_full = [pairs_o], [numeric_o], [cat_o], [full_o]
    for induty in valid_indutys:
        sub = df_q[df_q["SVC_INDUTY_CD_NM"] == induty]
        pairs_i, numeric_i, cat_i, full_i = rank_and_save(sub, label=induty)
        all_pairs.append(pairs_i)
        all_numeric.append(numeric_i)
        all_cat.append(cat_i)
        all_full.append(full_i)

    pairs_all = pd.concat(all_pairs, ignore_index=True)
    numeric_all = pd.concat(all_numeric, ignore_index=True)
    cat_all = pd.concat(all_cat, ignore_index=True)
    full_all = pd.concat(all_full, ignore_index=True)

    keep_cols = ["label", "RANK_GROUP", "RANK", "TRDAR_CD_NM", "SIGNGU_CD_NM", "ADSTRD_CD_NM",
                 "TRDAR_SE_CD_NM", "TRDAR_CLUSTER", "THSMON_SELNG_AMT"] + \
                (["TOP_INDUTY_NM", "N_INDUTY"] if "TOP_INDUTY_NM" in pairs_all.columns else []) + \
                [c for c in NUMERIC_FEATURES if c in pairs_all.columns]
    pairs_all[keep_cols].to_csv(OUT_DIR / "top_bottom_pairs.csv", index=False, encoding="utf-8-sig")
    numeric_all.to_csv(OUT_DIR / "factor_contrast_numeric.csv", index=False, encoding="utf-8-sig")
    cat_all.to_csv(OUT_DIR / "factor_contrast_categorical.csv", index=False, encoding="utf-8-sig")

    full_keep_cols = ["label", "TRDAR_CD_NM", "SIGNGU_CD_NM", "ADSTRD_CD_NM",
                       "TRDAR_SE_CD_NM", "TRDAR_CLUSTER", "THSMON_SELNG_AMT"] + \
                      [c for c in NUMERIC_FEATURES if c in full_all.columns]
    full_all[full_keep_cols].to_csv(OUT_DIR / "all_districts_ranked.csv", index=False, encoding="utf-8-sig")

    # ---- 3) 공통 요인 탐색: 여러 업종에서 반복적으로 큰 효과크기를 보이는 특성 ----
    per_induty_numeric = numeric_all[numeric_all["label"] != "전체"]
    common = (
        per_induty_numeric.assign(strong=lambda d: d["std_effect_size"].abs() >= COMMON_FACTOR_D_THRESHOLD)
        .groupby("feature")
        .agg(n_industries_strong=("strong", "sum"),
             n_industries_total=("label", "nunique"),
             mean_abs_effect=("std_effect_size", lambda s: s.abs().mean()))
        .reset_index()
    )
    common["share_strong"] = common["n_industries_strong"] / common["n_industries_total"]
    common = common.sort_values(["n_industries_strong", "mean_abs_effect"], ascending=False).reset_index(drop=True)
    common.to_csv(OUT_DIR / "common_factors_summary.csv", index=False, encoding="utf-8-sig")

    print(f"\n[공통 요인 탐색] {len(valid_indutys)}개 업종 중 몇 개에서 "
          f"|표준화효과크기| >= {COMMON_FACTOR_D_THRESHOLD} 로 Top/Bottom을 가르는지 집계")
    print(common.head(10).to_string(index=False))

    print(f"\n저장 완료 -> {OUT_DIR}")
    print("  - top_bottom_pairs.csv        : 전체+업종별 Top/Bottom 상권 목록")
    print("  - factor_contrast_numeric.csv : 라벨별 수치형 특성 대조 (효과크기순)")
    print("  - factor_contrast_categorical.csv : 라벨별 범주형 특성(상권유형 등) 대조")
    print("  - common_factors_summary.csv  : 업종을 넘나드는 공통 요인 후보 랭킹")
    print("  - all_districts_ranked.csv    : 라벨별 전체 상권 랭킹(자르기 전) — "
          "대시보드가 자치구 등으로 재필터링할 때 재랭킹용")


if __name__ == "__main__":
    main()
