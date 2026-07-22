"""
Layer 2 (기획서 3장) — SHAP Interaction Values + Friedman's H-statistic로
'사람은 못 보지만 데이터는 아는' 조건부 상호작용 후보를 발굴한다.

절차
----
1. Layer 1에서 학습한 모델(models/xgb_v1.joblib)을 불러와 TreeSHAP으로
   학습기간(train+val, 즉 2026 Q1 holdout 이전) 데이터의 SHAP interaction
   values를 계산한다. "발굴"은 과거 데이터로 하고, "증명"은 이미 Layer 1에서
   2026 Q1 hold-out 예측 성능으로 마쳤다(기획서의 발굴/증명 분리 원칙).
2. 변수쌍(i,j)별 |SHAP interaction| 평균으로 1차 랭킹 -> Top 후보.
3. 상위 후보에 한해 Friedman's H-statistic을 별도로 계산해 교차검증한다.
   (H-statistic은 partial dependence 기반이라 계산비용이 커서 전체 76x76
   쌍에는 적용 못 하고, SHAP으로 추린 후보에만 적용하는 2단계 설계.)
4. 최상위 조합 몇 개를 실제 데이터에서 예시로 뽑아 "조건 A x 조건 B일 때
   매출이 평균 대비 얼마나 달라지는가"를 사람이 읽을 수 있는 문장으로 출력.

사용법:
    python scripts/discover_interactions.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import CATEGORICAL_FEATURES, TARGET_LOG, TARGET_RAW, prepare, split_by_quarter  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
MODEL_PATH = ROOT / "models" / "xgb_v1.joblib"
OUT_DIR = ROOT / "data" / "interactions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHAP_SAMPLE_N = 2000       # SHAP interaction 계산에 쓸 표본 크기
TOP_K_PAIRS = 15           # 1차 SHAP 랭킹에서 추릴 후보 쌍 개수
HSTAT_SAMPLE_N = 800       # H-statistic partial dependence용 표본 크기
GRID_SIZE = 8              # 수치형 피처 PD 그리드 포인트 수

# lag/시간 분해 피처는 매출 자기상관·기계적 시간분해 때문에 상호작용 랭킹
# 최상위를 독식한다(예: YEAR x QUARTER_NUM은 같은 분기코드를 쪼갠 것이라 당연히
# 상호작용이 큼). 전체 랭킹 CSV에는 남기되, '발굴 스토리'용 Top-K 후보 선정과
# H-statistic 계산에서는 제외해서 업종x상권특성x경쟁x인구 같은 진짜 조건부
# 상호작용이 드러나게 한다.
MECHANICAL_FEATURES = {"PREV_Q_SALES_LOG", "EXPANDING_MEAN_SALES_LOG", "YEAR", "QUARTER_NUM"}

# 2026-07-14 검증: AGRDE_40_FLPOP_CO x AGRDE_60_ABOVE_FLPOP_CO의 H-statistic이
# 절대량(0.2275)에서 구성비(PCT_AGRDE_40_FLPOP x PCT_AGRDE_60_ABOVE_FLPOP, 0.0950)로
# 바꾸자 58% 줄었다 — 절대량 인구 컬럼들은 전부 TOT_FLPOP_CO와 상관계수 0.94~0.997로
# 사실상 같은 규모 변수라, 이들끼리의 '상호작용'은 대부분 공선성 착시다.
# TOT_FLPOP_CO(규모 자체)는 남기고, 구성비(PCT_*)로 대체 가능한 절대량 컬럼은
# '발굴 스토리' 랭킹에서 제외한다(모델 입력에서는 유지 — 예측 성능엔 도움될 수 있음).
RAW_DEMOGRAPHIC_COUNTS = {
    "ML_FLPOP_CO", "FML_FLPOP_CO",
    "AGRDE_10_FLPOP_CO", "AGRDE_20_FLPOP_CO", "AGRDE_30_FLPOP_CO", "AGRDE_40_FLPOP_CO",
    "AGRDE_50_FLPOP_CO", "AGRDE_60_ABOVE_FLPOP_CO",
    "TMZON_00_06_FLPOP_CO", "TMZON_06_11_FLPOP_CO", "TMZON_11_14_FLPOP_CO",
    "TMZON_14_17_FLPOP_CO", "TMZON_17_21_FLPOP_CO", "TMZON_21_24_FLPOP_CO",
    "MON_FLPOP_CO", "TUES_FLPOP_CO", "WED_FLPOP_CO", "THUR_FLPOP_CO",
    "FRI_FLPOP_CO", "SAT_FLPOP_CO", "SUN_FLPOP_CO",
}
EXCLUDE_FROM_DISCOVERY = MECHANICAL_FEATURES | RAW_DEMOGRAPHIC_COUNTS


def load_model():
    return joblib.load(MODEL_PATH)  # sklearn XGBRegressor 래퍼


def rank_shap_interactions(model, X_sample: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    print(f"[SHAP] interaction values 계산 중 (n={len(X_sample):,}, "
          f"{len(X_sample.columns)}피처)... 시간이 좀 걸립니다.")
    inter = explainer.shap_interaction_values(X_sample)  # (n, f, f)
    mean_abs = np.abs(inter).mean(axis=0)  # (f, f)

    cols = X_sample.columns.tolist()
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append({
                "feature_a": cols[i], "feature_b": cols[j],
                "mean_abs_shap_interaction": mean_abs[i, j] * 2,  # 대칭 성분 합산
            })
    ranked = pd.DataFrame(rows).sort_values("mean_abs_shap_interaction", ascending=False)
    return ranked.reset_index(drop=True), inter, cols


def grid_for(series: pd.Series, feat_name: str, size: int = GRID_SIZE):
    """범주형(정수 코드로 인코딩됨)은 실제 등장하는 코드값 상위 size개,
    수치형은 분위수 기반 그리드."""
    if feat_name in CATEGORICAL_FEATURES:
        vc = series.value_counts()
        return vc.index[:size].tolist()
    qs = np.linspace(0.05, 0.95, size)
    return sorted(set(series.quantile(qs).round(6).tolist()))


def partial_dependence_grid(model, X: pd.DataFrame,
                             feat_a: str, feat_b: str, grid_a, grid_b) -> np.ndarray:
    X_tmp = X.copy()
    surface = np.zeros((len(grid_a), len(grid_b)))
    for i, va in enumerate(grid_a):
        X_tmp[feat_a] = va
        for j, vb in enumerate(grid_b):
            X_tmp[feat_b] = vb
            surface[i, j] = model.predict(X_tmp).mean()
    return surface


def partial_dependence_1d(model, X: pd.DataFrame, feat: str, grid) -> np.ndarray:
    X_tmp = X.copy()
    out = np.zeros(len(grid))
    for i, v in enumerate(grid):
        X_tmp[feat] = v
        out[i] = model.predict(X_tmp).mean()
    return out


def friedman_h_statistic(model, X: pd.DataFrame, feat_a: str, feat_b: str) -> float:
    """H_jk^2 = sum[(PD_jk - PD_j - PD_k + mean_pred)^2] / sum[PD_jk^2]
    값이 클수록 두 변수가 단순 합(주효과)으로 설명 안 되는 상호작용이 강하다는 뜻."""
    ga = grid_for(X[feat_a], feat_a)
    gb = grid_for(X[feat_b], feat_b)
    pd_ab = partial_dependence_grid(model, X, feat_a, feat_b, ga, gb)
    pd_a = partial_dependence_1d(model, X, feat_a, ga)
    pd_b = partial_dependence_1d(model, X, feat_b, gb)
    mean_pred = model.predict(X).mean()

    centered = pd_ab - pd_a[:, None] - pd_b[None, :] + mean_pred
    numerator = np.sum(centered ** 2)
    denominator = np.sum((pd_ab - mean_pred) ** 2)
    if denominator == 0:
        return 0.0
    return float(np.sqrt(numerator / denominator))


def describe_example(df_raw: pd.DataFrame, feat_a: str, feat_b: str, shap_inter_col: np.ndarray,
                      X_sample: pd.DataFrame) -> None:
    """SHAP interaction 절대값이 가장 큰 실제 표본 하나를 사람이 읽을 문장으로 보여준다.
    df_raw는 인코딩 전 원본(문자열 라벨 보존)이라 여기서 조회해야 사람이 읽을 수 있다."""
    idx = np.argmax(np.abs(shap_inter_col))
    row_idx = X_sample.index[idx]
    row = df_raw.loc[row_idx]

    def label_for(feat):
        raw_val = row.get(feat)
        # 범주형 피처는 원본 df에 문자열 컬럼이 남아있으면 그걸 우선 보여준다
        name_col = {"SVC_INDUTY_CD": "SVC_INDUTY_CD_NM", "TRDAR_CD": "TRDAR_CD_NM"}.get(feat)
        if name_col and name_col in row.index:
            return f"{row[name_col]}"
        return f"{raw_val!r}"

    print(f"    예시: {row.get('SIGNGU_CD_NM','?')} / {row.get('SVC_INDUTY_CD_NM','?')} "
          f"/ {row.get('STDR_YYQU_CD','?')} 분기 — "
          f"{feat_a}={label_for(feat_a)}, {feat_b}={label_for(feat_b)}, "
          f"실제매출={row.get(TARGET_RAW):,.0f}원, SHAP상호작용기여도={shap_inter_col[idx]:+.4f}(log스케일)")


def main() -> None:
    if not PANEL_PATH.exists() or not MODEL_PATH.exists():
        sys.exit("panel_features.parquet 또는 xgb_v1.joblib이 없습니다. 이전 단계를 먼저 실행하세요.")

    df_full = pd.read_parquet(PANEL_PATH)
    X, y, feature_cols, df_sorted = prepare(df_full)
    train_mask, val_mask, holdout_mask = split_by_quarter(df_sorted)
    discover_mask = train_mask | val_mask  # 발굴은 hold-out 이전 데이터로만

    model = load_model()

    rng = np.random.default_rng(42)
    pool_idx = X[discover_mask].index
    sample_idx = rng.choice(pool_idx, size=min(SHAP_SAMPLE_N, len(pool_idx)), replace=False)
    X_sample = X.loc[sample_idx]

    ranked, inter, cols = rank_shap_interactions(model, X_sample)
    ranked.to_csv(OUT_DIR / "shap_interaction_ranking_full.csv", index=False, encoding="utf-8-sig")

    print(f"\n[SHAP 랭킹 Top {TOP_K_PAIRS} (전체, lag/시간 포함)]")
    print(ranked.head(TOP_K_PAIRS).to_string(index=False))

    business_ranked = ranked[
        ~ranked["feature_a"].isin(EXCLUDE_FROM_DISCOVERY) & ~ranked["feature_b"].isin(EXCLUDE_FROM_DISCOVERY)
    ].reset_index(drop=True)
    business_ranked.to_csv(OUT_DIR / "shap_interaction_ranking_business_only.csv",
                            index=False, encoding="utf-8-sig")
    print(f"\n[SHAP 랭킹 Top {TOP_K_PAIRS} (lag/시간/절대량인구 제외 — '발굴 스토리'용)]")
    print(business_ranked.head(TOP_K_PAIRS).to_string(index=False))

    top_pairs = business_ranked.head(TOP_K_PAIRS)

    print("\n[Top 5 조합의 실제 데이터 예시]")
    col_idx = {c: i for i, c in enumerate(cols)}
    for _, r in top_pairs.head(5).iterrows():
        a, b = r["feature_a"], r["feature_b"]
        pair_shap = inter[:, col_idx[a], col_idx[b]] * 2
        print(f"  [{a} x {b}]")
        describe_example(df_sorted, a, b, pair_shap, X_sample)

    print(f"\n[Friedman's H-statistic 교차검증] (표본 n={HSTAT_SAMPLE_N})")
    hstat_sample_idx = rng.choice(pool_idx, size=min(HSTAT_SAMPLE_N, len(pool_idx)), replace=False)
    X_hstat = X.loc[hstat_sample_idx]

    h_results = []
    for _, r in top_pairs.iterrows():
        a, b = r["feature_a"], r["feature_b"]
        h = friedman_h_statistic(model, X_hstat, a, b)
        h_results.append({"feature_a": a, "feature_b": b,
                           "mean_abs_shap_interaction": r["mean_abs_shap_interaction"],
                           "friedman_h": h})
        print(f"  {a:28s} x {b:28s}  SHAP={r['mean_abs_shap_interaction']:.4f}  H={h:.4f}")

    h_df = pd.DataFrame(h_results).sort_values("friedman_h", ascending=False)
    h_df.to_csv(OUT_DIR / "top_candidates_shap_and_hstat.csv", index=False, encoding="utf-8-sig")

    print("\n[SHAP과 H-statistic 둘 다 상위인 조합 — 가장 신뢰할 만한 후보]")
    both_high = h_df[h_df["friedman_h"] >= h_df["friedman_h"].median()]
    print(both_high.head(8).to_string(index=False))

    print(f"\n저장 완료 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
