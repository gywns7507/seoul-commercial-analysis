"""
Layer 2 확장 — 상위 2-way 후보에 세 번째 축을 얹어 3-way 상호작용을 검증한다.

기획서가 명시한 핵심 차별점("3중 이상의 조건부 상호작용은 인간은 못 보지만
AI는 포착 가능")을 실제로 보여주는 단계. 76개 피처 전체에 대한 3-way 전수
탐색(약 70,000개 조합)은 계산량·데이터 희소성 문제로 비현실적이라, 이미
검증된 상위 2-way 후보(top_candidates_shap_and_hstat.csv)에 세 번째 축을
하나씩 얹어 확장하는 방식으로 진행한다 (decisions.md 2026-07-14 "방법론 정리" 참고).

두 가지 방법을 함께 쓴다:
1. 층화 SHAP interaction — 이미 계산한 2-way SHAP interaction 값을 세 번째
   변수의 값(그룹)별로 나눠서, 그룹마다 상호작용 크기가 다른지 본다.
   (직관적이고 빠름 — 기존 계산을 재사용, 재계산 없음)
2. 3-way Friedman's H-statistic — partial dependence 기반으로 두 변수의
   상호작용이 세 번째 변수를 조건으로 걸었을 때도 '단순 합으로 설명 안 되는
   진짜 3중 효과'로 남는지 정량 검증. (더 느리지만 더 엄밀함)

사용법:
    python scripts/discover_3way.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover_interactions import (  # noqa: E402
    grid_for, partial_dependence_1d, partial_dependence_grid,
)
from train_model import TARGET_RAW, prepare, split_by_quarter  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
MODEL_PATH = ROOT / "models" / "xgb_v1.joblib"
OUT_DIR = ROOT / "data" / "interactions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHAP_SAMPLE_N = 2000
HSTAT_SAMPLE_N = 800
GRID_SIZE_3D = 5   # 3D grid는 2D보다 훨씬 비싸서(그리드^3) 축소

# 상위 2-way 후보 + 붙여볼 세 번째 축. (a, b)는 기존에 확인된 쌍, c가 추가 축.
CANDIDATE_TRIPLES = [
    ("SVC_INDUTY_CD", "FRC_STOR_CO", "TRDAR_SE_CD_NM"),
    ("SVC_INDUTY_CD", "SIMILR_INDUTY_STOR_CO", "TRDAR_SE_CD_NM"),
    ("SVC_INDUTY_CD", "FRC_STOR_CO", "QUARTER_NUM"),
    ("SIMILR_INDUTY_STOR_CO", "NET_ENTRY_RATE", "SVC_INDUTY_CD"),
    ("SVC_INDUTY_CD", "PCT_AGRDE_40_FLPOP", "TRDAR_SE_CD_NM"),
]


def partial_dependence_3d(model, X: pd.DataFrame, fa: str, fb: str, fc: str,
                           ga, gb, gc) -> np.ndarray:
    X_tmp = X.copy()
    surface = np.zeros((len(ga), len(gb), len(gc)))
    for i, va in enumerate(ga):
        X_tmp[fa] = va
        for j, vb in enumerate(gb):
            X_tmp[fb] = vb
            for k, vc in enumerate(gc):
                X_tmp[fc] = vc
                surface[i, j, k] = model.predict(X_tmp).mean()
    return surface


def friedman_h3_statistic(model, X: pd.DataFrame, fa: str, fb: str, fc: str) -> float:
    """3-way H-statistic: PD_abc에서 하위 2-way·1-way 성분을 다 빼고 남는
    '진짜 3중 상호작용'이 PD_abc 변동의 몇 %를 차지하는지."""
    ga = grid_for(X[fa], fa, size=GRID_SIZE_3D)
    gb = grid_for(X[fb], fb, size=GRID_SIZE_3D)
    gc = grid_for(X[fc], fc, size=GRID_SIZE_3D)

    pd_abc = partial_dependence_3d(model, X, fa, fb, fc, ga, gb, gc)
    pd_ab = partial_dependence_grid(model, X, fa, fb, ga, gb)
    pd_ac = partial_dependence_grid(model, X, fa, fc, ga, gc)
    pd_bc = partial_dependence_grid(model, X, fb, fc, gb, gc)
    pd_a = partial_dependence_1d(model, X, fa, ga)
    pd_b = partial_dependence_1d(model, X, fb, gb)
    pd_c = partial_dependence_1d(model, X, fc, gc)
    mean_pred = model.predict(X).mean()

    centered = (
        pd_abc
        - pd_ab[:, :, None] - pd_ac[:, None, :] - pd_bc[None, :, :]
        + pd_a[:, None, None] + pd_b[None, :, None] + pd_c[None, None, :]
        - mean_pred
    )
    numerator = np.sum(centered ** 2)
    denominator = np.sum((pd_abc - mean_pred) ** 2)
    if denominator == 0:
        return 0.0
    return float(np.sqrt(numerator / denominator))


def stratified_shap_interaction(model, X_sample: pd.DataFrame, fa: str, fb: str, fc: str,
                                 df_raw: pd.DataFrame) -> pd.DataFrame:
    """이미 계산한 2-way SHAP interaction(fa,fb)을 fc의 값별로 나눠서 비교."""
    explainer = shap.TreeExplainer(model)
    inter = explainer.shap_interaction_values(X_sample)
    cols = X_sample.columns.tolist()
    i, j = cols.index(fa), cols.index(fb)
    pair_shap = np.abs(inter[:, i, j]) * 2

    labels = df_raw.loc[X_sample.index, fc]
    name_col = {"SVC_INDUTY_CD": "SVC_INDUTY_CD_NM"}.get(fc)
    if name_col and name_col in df_raw.columns:
        labels = df_raw.loc[X_sample.index, name_col]

    tmp = pd.DataFrame({"group": labels.values, "abs_shap_interaction": pair_shap})
    out = tmp.groupby("group")["abs_shap_interaction"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    return out


def main() -> None:
    df_full = pd.read_parquet(PANEL_PATH)
    X, y, feature_cols, df_sorted = prepare(df_full)
    train_mask, val_mask, holdout_mask = split_by_quarter(df_sorted)
    discover_mask = train_mask | val_mask

    model = joblib.load(MODEL_PATH)
    rng = np.random.default_rng(42)
    pool_idx = X[discover_mask].index

    shap_sample_idx = rng.choice(pool_idx, size=min(SHAP_SAMPLE_N, len(pool_idx)), replace=False)
    X_shap_sample = X.loc[shap_sample_idx]
    hstat_sample_idx = rng.choice(pool_idx, size=min(HSTAT_SAMPLE_N, len(pool_idx)), replace=False)
    X_hstat = X.loc[hstat_sample_idx]

    results = []
    for fa, fb, fc in CANDIDATE_TRIPLES:
        print(f"\n{'='*70}\n[{fa} x {fb}] + 세번째 축 [{fc}]\n{'='*70}")

        print(f"-- 층화 SHAP interaction ({fc} 그룹별) --")
        strat = stratified_shap_interaction(model, X_shap_sample, fa, fb, fc, df_sorted)
        print(strat.head(8).to_string())
        spread = strat["mean"].max() - strat["mean"].min()
        print(f"그룹 간 편차(최대-최소): {spread:.4f}")

        print(f"\n-- 3-way Friedman's H-statistic (grid={GRID_SIZE_3D}) --")
        h3 = friedman_h3_statistic(model, X_hstat, fa, fb, fc)
        print(f"H_{fa[:6]}.{fb[:6]}.{fc[:6]} = {h3:.4f}")

        results.append({
            "feature_a": fa, "feature_b": fb, "feature_c": fc,
            "shap_group_spread": spread, "friedman_h3": h3,
        })

    result_df = pd.DataFrame(results).sort_values("friedman_h3", ascending=False)
    print(f"\n{'='*70}\n[요약: 3-way 후보 랭킹]\n{'='*70}")
    print(result_df.to_string(index=False))
    result_df.to_csv(OUT_DIR / "3way_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장 완료 -> {OUT_DIR / '3way_candidates.csv'}")


if __name__ == "__main__":
    main()
