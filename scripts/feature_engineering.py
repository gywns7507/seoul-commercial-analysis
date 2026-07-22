"""
상호작용 후보 피처 생성 + 상권 유형 클러스터링 기반 파생변수 (기획서 5장 "팀원 2" 역할).

입력: data/panel_model.parquet (전처리 완료된 모델링용 패널)
출력: data/panel_features.parquet

설계 원칙
---------
- 원본 컬럼은 전부 보존하고 파생 컬럼만 추가한다 (원본 skew/이상치 정책은 이미 prep_model_data.py에서 결정됨).
- 절대량(매출액·인구수)은 상권 규모에 지배당해 "그냥 큰 상권"과 "구성이 특이한 상권"을 구분 못 한다.
  그래서 대부분의 파생피처는 절대량이 아니라 "구성비(比)"로 만든다 — 규모를 통제해야
  SHAP Interaction이 규모 그 자체가 아니라 진짜 조건 조합을 잡아낼 수 있다.
- 분모가 0이면 나눗셈 결과는 NaN으로 둔다(0으로 억지로 채우지 않음 — decisions.md 결정 1과 동일 원칙).

사용법:
    python scripts/feature_engineering.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "panel_model.parquet"
OUT_PATH = ROOT / "data" / "panel_features.parquet"

AGE_BANDS = ["10", "20", "30", "40", "50", "60_ABOVE"]
TMZONS = ["00_06", "06_11", "11_14", "14_17", "17_21", "21_24"]


def safe_ratio(num: pd.Series, denom: pd.Series) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / denom
    return r.replace([np.inf, -np.inf], np.nan)


def add_flpop_ratios(df: pd.DataFrame) -> list[str]:
    """생활인구 구성비 — 절대 인구수 대신 '어떤 사람들이 오는가'를 나타낸다."""
    new_cols = []
    df["PCT_ML_FLPOP"] = safe_ratio(df["ML_FLPOP_CO"], df["TOT_FLPOP_CO"])
    new_cols.append("PCT_ML_FLPOP")
    for band in AGE_BANDS:
        col = f"PCT_AGRDE_{band}_FLPOP"
        df[col] = safe_ratio(df[f"AGRDE_{band}_FLPOP_CO"], df["TOT_FLPOP_CO"])
        new_cols.append(col)
    for tz in TMZONS:
        col = f"PCT_TMZON_{tz}_FLPOP"
        df[col] = safe_ratio(df[f"TMZON_{tz}_FLPOP_CO"], df["TOT_FLPOP_CO"])
        new_cols.append(col)
    weekly_total = df[["MON_FLPOP_CO", "TUES_FLPOP_CO", "WED_FLPOP_CO", "THUR_FLPOP_CO",
                        "FRI_FLPOP_CO", "SAT_FLPOP_CO", "SUN_FLPOP_CO"]].sum(axis=1)
    df["FLPOP_WKEND_RATIO"] = safe_ratio(df["SAT_FLPOP_CO"] + df["SUN_FLPOP_CO"], weekly_total)
    new_cols.append("FLPOP_WKEND_RATIO")
    return new_cols


def add_selng_ratios(df: pd.DataFrame) -> list[str]:
    """매출 구성비 + 객단가 — '얼마나 파는가'가 아니라 '누구에게, 언제, 얼마짜리로 파는가'."""
    new_cols = []
    df["AVG_TICKET"] = safe_ratio(df["THSMON_SELNG_AMT"], df["THSMON_SELNG_CO"])
    new_cols.append("AVG_TICKET")
    df["PCT_ML_SELNG"] = safe_ratio(df["ML_SELNG_AMT"], df["THSMON_SELNG_AMT"])
    new_cols.append("PCT_ML_SELNG")
    for band in AGE_BANDS:
        col = f"PCT_AGRDE_{band}_SELNG"
        df[col] = safe_ratio(df[f"AGRDE_{band}_SELNG_AMT"], df["THSMON_SELNG_AMT"])
        new_cols.append(col)
    for tz in TMZONS:
        col = f"PCT_TMZON_{tz}_SELNG"
        df[col] = safe_ratio(df[f"TMZON_{tz}_SELNG_AMT"], df["THSMON_SELNG_AMT"])
        new_cols.append(col)
    df["SELNG_WKEND_RATIO"] = safe_ratio(df["WKEND_SELNG_AMT"], df["THSMON_SELNG_AMT"])
    new_cols.append("SELNG_WKEND_RATIO")
    return new_cols


def add_competition_features(df: pd.DataFrame) -> list[str]:
    """경쟁강도·수급 — 기획서 3장 '경쟁강도(수요 대비 공급)'를 실제 비율로 구체화."""
    new_cols = []
    df["COMPETITION_SHARE"] = safe_ratio(df["STOR_CO"], df["SIMILR_INDUTY_STOR_CO"])
    new_cols.append("COMPETITION_SHARE")
    df["FRC_RATIO"] = safe_ratio(df["FRC_STOR_CO"], df["STOR_CO"])
    new_cols.append("FRC_RATIO")
    df["NET_ENTRY_RATE"] = df["OPBIZ_RT"] - df["CLSBIZ_RT"]
    new_cols.append("NET_ENTRY_RATE")
    df["SALES_PER_STORE"] = safe_ratio(df["THSMON_SELNG_AMT"], df["STOR_CO"])
    new_cols.append("SALES_PER_STORE")
    return new_cols


def add_attraction_features(df: pd.DataFrame) -> list[str]:
    """인구 대비 흡인력/공급밀도 — 상권 규모를 통제한 뒤 남는 '진짜 흡인력' 신호."""
    new_cols = []
    df["SALES_PER_FLPOP"] = safe_ratio(df["THSMON_SELNG_AMT"], df["TOT_FLPOP_CO"])
    new_cols.append("SALES_PER_FLPOP")
    df["STOR_PER_1K_FLPOP"] = safe_ratio(df["STOR_CO"] * 1000, df["TOT_FLPOP_CO"])
    new_cols.append("STOR_PER_1K_FLPOP")
    df["FCLTY_DENSITY"] = safe_ratio(df["VIATR_FCLTY_CO"] * 10000, df["RELM_AR"])
    new_cols.append("FCLTY_DENSITY")
    return new_cols


def build_cluster_profile(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """상권x분기 단위로 중복 제거한 '상권 성격' 프로필. 업종 차원은 관련 없으므로 뺀다."""
    profile_cols = [
        "PCT_ML_FLPOP", "PCT_AGRDE_20_FLPOP", "PCT_AGRDE_30_FLPOP", "PCT_AGRDE_40_FLPOP",
        "PCT_AGRDE_50_FLPOP", "PCT_AGRDE_60_ABOVE_FLPOP",
        "PCT_TMZON_00_06_FLPOP", "PCT_TMZON_11_14_FLPOP", "PCT_TMZON_17_21_FLPOP",
        "FLPOP_WKEND_RATIO", "FCLTY_DENSITY",
    ]
    keys = ["TRDAR_CD", "STDR_YYQU_CD"]
    profile = df[keys + profile_cols].drop_duplicates(subset=keys).copy()
    profile["LOG_TOT_FLPOP"] = np.log1p(df.drop_duplicates(subset=keys)["TOT_FLPOP_CO"].values)
    profile_cols = profile_cols + ["LOG_TOT_FLPOP"]
    return profile, profile_cols


def fit_cluster(profile: pd.DataFrame, feature_cols: list[str], k_range=range(3, 9)) -> tuple[np.ndarray, int]:
    X = profile[feature_cols].copy()
    X = X.fillna(X.median())  # 클러스터링은 결측을 못 다루므로 이 단계에서만 중앙값 대체
    Xs = StandardScaler().fit_transform(X)

    best_k, best_score, best_labels = None, -1, None
    print("[클러스터 k 탐색] silhouette score")
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels, sample_size=10000, random_state=42)
        print(f"  k={k}: {score:.4f}")
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels

    print(f"[선택] k={best_k} (silhouette={best_score:.4f})")
    return best_labels, best_k


def describe_clusters(profile: pd.DataFrame, feature_cols: list[str], labels: np.ndarray) -> None:
    profile = profile.copy()
    profile["CLUSTER"] = labels
    print("\n[클러스터별 프로필 평균]")
    summary = profile.groupby("CLUSTER")[feature_cols].mean().round(3)
    summary["n"] = profile.groupby("CLUSTER").size()
    print(summary.to_string())


def main() -> None:
    if not IN_PATH.exists():
        sys.exit(f"{IN_PATH} 가 없습니다. 먼저 scripts/prep_model_data.py를 실행하세요.")

    df = pd.read_parquet(IN_PATH)
    print(f"[read] {len(df):,}행, {len(df.columns)}컬럼")

    added = []
    added += add_flpop_ratios(df)
    added += add_selng_ratios(df)
    added += add_competition_features(df)
    added += add_attraction_features(df)
    print(f"[피처 추가] {len(added)}개: {added}")

    profile, cluster_feature_cols = build_cluster_profile(df)
    print(f"\n[클러스터링 대상] 상권x분기 고유 조합 {len(profile):,}건, 피처 {len(cluster_feature_cols)}개")
    labels, k = fit_cluster(profile, cluster_feature_cols)
    describe_clusters(profile, cluster_feature_cols, labels)

    profile["TRDAR_CLUSTER"] = labels
    df = df.merge(profile[["TRDAR_CD", "STDR_YYQU_CD", "TRDAR_CLUSTER"]],
                  on=["TRDAR_CD", "STDR_YYQU_CD"], how="left")
    df["TRDAR_CLUSTER"] = df["TRDAR_CLUSTER"].astype("Int64")

    print(f"\n[최종] {len(df):,}행, {len(df.columns)}컬럼 (원본 {len(added)+1}개 파생컬럼 추가: "
          f"피처 {len(added)}개 + TRDAR_CLUSTER)")

    df.to_parquet(OUT_PATH, index=False)
    print(f"저장 완료 -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
