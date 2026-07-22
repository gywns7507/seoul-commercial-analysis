"""
Layer 3 (기획서 3장) — 증명·방어.

① 대조군 검증
   주효과(main-effect)만 쓸 수 있는 모델 vs 상호작용을 쓸 수 있는 모델의
   hold-out(2026 Q1) 예측 성능을 비교한다. "주효과만 쓰는 모델"은 트리 depth를
   1로 제한해서 만든다 — depth=1이면 각 트리가 변수 하나만 스플릿하므로
   앙상블 전체가 변수별 함수의 단순 합(=GAM과 동치)이 되어 상호작용을 원천적으로
   표현할 수 없다. 같은 피처·같은 타겟·같은 시계열 분할에서 depth만 다르므로
   깨끗한 비교(ablation)가 된다. 상호작용 모델이 확실히 더 잘 맞히면, 그게
   '숨은 상호작용이 실재한다'는 증거다.

② 교란 통제
   "결국 부자 동네라서 그런 거 아니냐"는 반박을 방어하기 위해:
   1) 상권 고정효과(TRDAR_CD)·계절성(YEAR, QUARTER_NUM)만으로 매출을 설명하는
      '교란변수 전용 모델'을 학습한다.
   2) 실제값 - 이 모델의 예측값 = 잔차(residual). 즉 "그 상권·그 시기라서
      원래 그런 매출 수준"을 다 제거하고 남은 부분이다.
   3) 이 잔차를 업종·경쟁강도·프랜차이즈밀도 같은 '조건' 피처들로 다시
      설명하는 모델을 학습하고, 거기서도 상위 상호작용(H-statistic)이
      살아남는지 확인한다. 살아남으면 "그 동네라서"로 설명이 안 되는,
      조건 자체의 효과라는 뜻이다.

사용법:
    python scripts/layer3_validate.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover_interactions import friedman_h_statistic  # noqa: E402
from train_model import TARGET_LOG, evaluate, prepare, split_by_quarter  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
FULL_MODEL_PATH = ROOT / "models" / "xgb_v1.joblib"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "data" / "interactions"

CONFOUND_FEATURES = ["TRDAR_CD", "YEAR", "QUARTER_NUM"]
CONDITION_FEATURES = [
    "SVC_INDUTY_CD", "TRDAR_SE_CD_NM", "SIGNGU_CD_NM", "TRDAR_CLUSTER",
    "SIMILR_INDUTY_STOR_CO", "STOR_CO", "FRC_STOR_CO", "FRC_RATIO",
    "OPBIZ_RT", "CLSBIZ_RT", "NET_ENTRY_RATE", "COMPETITION_SHARE", "STOR_PER_1K_FLPOP",
    "TOT_FLPOP_CO", "PCT_ML_FLPOP", "FLPOP_WKEND_RATIO",
    "PCT_AGRDE_10_FLPOP", "PCT_AGRDE_20_FLPOP", "PCT_AGRDE_30_FLPOP", "PCT_AGRDE_40_FLPOP",
    "PCT_AGRDE_50_FLPOP", "PCT_AGRDE_60_ABOVE_FLPOP",
    "PCT_TMZON_00_06_FLPOP", "PCT_TMZON_06_11_FLPOP", "PCT_TMZON_11_14_FLPOP",
    "PCT_TMZON_14_17_FLPOP", "PCT_TMZON_17_21_FLPOP", "PCT_TMZON_21_24_FLPOP",
    "FCLTY_DENSITY", "VIATR_FCLTY_CO",
]

CANDIDATE_PAIRS = [
    ("SVC_INDUTY_CD", "FRC_STOR_CO"),
    ("TRDAR_SE_CD_NM", "FRC_STOR_CO"),
    ("SVC_INDUTY_CD", "SIMILR_INDUTY_STOR_CO"),
    ("SIMILR_INDUTY_STOR_CO", "NET_ENTRY_RATE"),
    ("TRDAR_SE_CD_NM", "SVC_INDUTY_CD"),
]


def part1_main_effect_vs_interaction(X, y, feature_cols, train_mask, val_mask, holdout_mask):
    print("=" * 70)
    print("① 대조군 검증 — 주효과 전용(depth=1) vs 상호작용 허용(depth=7) 모델")
    print("=" * 70)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_holdout, y_holdout = X[holdout_mask], y[holdout_mask]

    main_effect_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=1,          # 핵심: 트리당 변수 1개만 스플릿 -> 상호작용 불가능
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
    )
    main_effect_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_it = main_effect_model.best_iteration
    pred_main = main_effect_model.predict(X_holdout, iteration_range=(0, best_it + 1))

    full_model = joblib.load(FULL_MODEL_PATH)
    pred_full = full_model.predict(X_holdout)

    print(f"\n주효과 전용 모델: {best_it+1}개 트리(depth=1)")
    r_main = evaluate(y_holdout, pred_main, "주효과 전용(depth=1) @ holdout")
    r_full = evaluate(y_holdout, pred_full, "상호작용 허용(depth=7, 정식모델) @ holdout")

    improve = (1 - r_full["mae_raw"] / r_main["mae_raw"]) * 100
    r2_gap = r_full["r2_log"] - r_main["r2_log"]
    print(f"\n[결론] 상호작용 모델이 주효과 전용 모델보다 MAE {improve:+.1f}% "
          f"{'개선' if improve > 0 else '악화'}, R2(log) 격차 {r2_gap:+.4f}")
    print("이 격차가 '사람 눈엔 안 보이는 상호작용이 실제로 예측력에 기여한다'는 정량적 증거.")

    joblib.dump(main_effect_model, MODEL_DIR / "xgb_main_effect_only.joblib")
    return {"mae_main": r_main["mae_raw"], "mae_full": r_full["mae_raw"],
            "r2_main": r_main["r2_log"], "r2_full": r_full["r2_log"], "mae_improve_pct": improve}


def part2_confound_control(X, y, feature_cols, df_sorted, train_mask, val_mask, holdout_mask):
    print("\n" + "=" * 70)
    print("② 교란 통제 — 상권 고정효과·계절성 통제 후에도 상호작용이 남는가")
    print("=" * 70)

    discover_mask = train_mask | val_mask
    X_train, y_train = X.loc[train_mask, CONFOUND_FEATURES], y[train_mask]
    X_val, y_val = X.loc[val_mask, CONFOUND_FEATURES], y[val_mask]

    print(f"\n-- 1단계: 교란변수 전용 모델 (피처: {CONFOUND_FEATURES}) --")
    confound_model = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=1500, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        early_stopping_rounds=50, eval_metric="rmse", random_state=42,
    )
    confound_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    best_it = confound_model.best_iteration

    X_discover_confound = X.loc[discover_mask, CONFOUND_FEATURES]
    pred_confound = confound_model.predict(X_discover_confound, iteration_range=(0, best_it + 1))
    residual = y[discover_mask].values - pred_confound
    r2_confound = r2_score(y[discover_mask], pred_confound)
    print(f"교란변수 전용 모델의 설명력: R2(log)={r2_confound:.4f} "
          f"(= '그 상권·그 시기라서 원래 그런 매출 수준'으로 설명되는 비율)")

    print(f"\n-- 2단계: 잔차를 조건 피처({len(CONDITION_FEATURES)}개)로 재설명 --")
    df_resid = X.loc[discover_mask, CONDITION_FEATURES].copy()
    df_resid["_residual"] = residual

    n = len(df_resid)
    cut = int(n * 0.9)
    idx_shuffled = np.random.RandomState(42).permutation(n)
    train_idx, val_idx = idx_shuffled[:cut], idx_shuffled[cut:]

    condition_model = xgb.XGBRegressor(
        objective="reg:squarederror", n_estimators=1500, learning_rate=0.05,
        max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        early_stopping_rounds=50, eval_metric="rmse", random_state=42,
    )
    Xc, yc = df_resid[CONDITION_FEATURES], df_resid["_residual"]
    condition_model.fit(
        Xc.iloc[train_idx], yc.iloc[train_idx],
        eval_set=[(Xc.iloc[val_idx], yc.iloc[val_idx])], verbose=False,
    )
    pred_resid = condition_model.predict(Xc)
    r2_condition = r2_score(yc, pred_resid)
    print(f"조건 피처가 '잔차'(교란 통제 후 남은 부분)를 설명하는 정도: R2={r2_condition:.4f}")
    print("(0보다 확실히 크면 상권·시기로 설명 안 되는 조건 자체의 효과가 남아있다는 뜻)")

    print(f"\n-- 3단계: 잔차 기준으로도 상위 상호작용이 살아남는지 H-statistic 재계산 --")
    rng = np.random.default_rng(42)
    hstat_idx = rng.choice(Xc.index, size=min(800, len(Xc)), replace=False)
    X_hstat = Xc.loc[hstat_idx]

    rows = []
    for a, b in CANDIDATE_PAIRS:
        h_resid = friedman_h_statistic(condition_model, X_hstat, a, b)
        rows.append({"feature_a": a, "feature_b": b, "friedman_h_on_residual": h_resid})
        print(f"  {a:24s} x {b:24s}  H(잔차 기준)={h_resid:.4f}")

    result_df = pd.DataFrame(rows)
    result_df.to_csv(OUT_DIR / "layer3_confound_control.csv", index=False, encoding="utf-8-sig")
    joblib.dump(confound_model, MODEL_DIR / "xgb_confound_only.joblib")
    joblib.dump(condition_model, MODEL_DIR / "xgb_condition_on_residual.joblib")

    return {"r2_confound": r2_confound, "r2_condition_on_residual": r2_condition, "pairs": result_df}


def main() -> None:
    df_full = pd.read_parquet(PANEL_PATH)
    X, y, feature_cols, df_sorted = prepare(df_full)
    train_mask, val_mask, holdout_mask = split_by_quarter(df_sorted)

    part1 = part1_main_effect_vs_interaction(X, y, feature_cols, train_mask, val_mask, holdout_mask)
    part2 = part2_confound_control(X, y, feature_cols, df_sorted, train_mask, val_mask, holdout_mask)

    print("\n" + "=" * 70)
    print("[Layer 3 요약]")
    print("=" * 70)
    print(f"① MAE 개선 {part1['mae_improve_pct']:+.1f}%, R2(log) 격차 "
          f"{part1['r2_full']-part1['r2_main']:+.4f} (상호작용 모델이 이겨야 함)")
    print(f"② 교란(상권+시기) 설명력 R2={part2['r2_confound']:.4f}, "
          f"잔차를 조건피처로 설명 R2={part2['r2_condition_on_residual']:.4f} "
          f"(0보다 커야 '그 동네라서'가 아닌 조건 자체 효과)")
    print(part2["pairs"].to_string(index=False))


if __name__ == "__main__":
    main()
