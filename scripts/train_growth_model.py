"""
새 기획서(new_상권분석_기획서.md) 2장 7단계 — 성장 가능성 예측.

Layer 1(train_model.py)은 매출의 '수준'(현재 얼마나 버는가)을 예측하는 모델이라,
"지금은 낮지만 앞으로 오를 상권"을 찾는 데는 쓸 수 없다. 이 스크립트는 타겟을
**다음 분기로의 매출 증가율**로 바꾼 별도 XGBoost 모델을 새로 학습한다
(기획서 5장 "목표 변수 후보: 분기별 매출 증가율" 채택).

타겟 정의
--------
GROWTH_TARGET(t) = log(매출_{t+1}) - log(매출_t)
  같은 상권x업종 셀에서, 분기 t의 피처로 분기 t+1으로의 성장을 예측한다
  (t+1 시점 정보는 전혀 쓰지 않음 — 미래를 그 미래의 정보로 맞히면 의미 없음).
  분기가 연속하지 않는 경우(그 상권x업종이 중간에 관측이 빠진 경우)는 계산에서 제외.

Layer 1과의 차이 — 현재 매출수준(THSMON_SELNG_AMT_LOG1P) 처리
--------------------------------------------------------
Layer 1은 이 컬럼이 타겟 자체라 피처에서 제외했지만, 여기선 타겟이 아니라(성장률이
타겟) "현재 얼마나 버는지"가 미래 성장률을 예측하는 정당한 정보(평균회귀 신호 —
이미 아주 높은 상권은 추가 성장 여력이 작을 수 있음)라 피처로 포함한다.

검증 프로토콜 (기획서 3장)
------------------------
과거 분기(t)의 피처로 그다음 분기(t+1)의 실제 성장을 예측하는 hold-out을 그대로
적용한다 — holdout t=2025Q4로 만든 예측이 실제 2026Q1 성장과 방향이 맞아떨어지는지
(순위상관, 예측 성장률 십분위별 실제 성장률 단조성)로 "신호가 우연이 아님"을 확인한다.
그 다음, 실제 미래(2026Q2 이후)는 아직 없으므로 2026Q1 시점 피처로 다음 분기 성장을
"예측만" 해서 저평가·성장유망 상권 후보 리스트를 만든다(정답은 없음 — 이게 기획서가
원하는 최종 산출물).

2026-07-18 확장 — 대시보드 "기준분기 선택" 기능을 위해 예측 범위를 전체 유효
분기로 넓힘: 모델은 그대로(재학습 없음), train+val+holdout 전 구간(약 42만 행)에
대해 한 번에 예측을 돌려 SPLIT 딱지(TRAIN/VAL/HOLDOUT)를 붙인다. 주의할 점은
TRAIN 구간은 모델이 학습 때 이미 본 데이터라, 여기서 "예측 vs 실제"가 잘 맞는 건
당연하고(외운 것을 맞히는 셈) 모델의 진짜 실력을 보여주는 증거가 아니다 — VAL·
HOLDOUT만 진짜 검증이다. 대시보드는 이 구분을 사용자에게 그대로 보여줘야 한다.

사용법:
    python scripts/train_growth_model.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import (  # noqa: E402
    CATEGORICAL_FEATURES, EXPLICIT_DROP, TARGET_LOG, TARGET_RAW,
    add_lag_features, encode_categoricals,
)

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "panel_features.parquet"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR = ROOT / "data" / "growth"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROWTH_TARGET_COL = "GROWTH_TARGET"
# 분기매출이 이 아래인 셀은 로그성장률이 "0에 가까운 분모"로 튀는 경우가 많아
# (거의 0원짜리 셀이 조금만 늘어도 log성장률이 극단적으로 커짐) 추천 후보에서 제외.
MIN_SALES_FLOOR = 1_000_000


def prepare_growth(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list, pd.DataFrame]:
    df = df.copy()
    df["YEAR"] = df["STDR_YYQU_CD"].str[:4].astype(int)
    df["QUARTER_NUM"] = df["STDR_YYQU_CD"].str[4:].astype(int)
    df = add_lag_features(df)  # 정렬 + PREV_Q_SALES_LOG/EXPANDING_MEAN_SALES_LOG 추가, TRDAR_CD/SVC_INDUTY_CD/분기순 정렬됨

    quarters_sorted = sorted(df["STDR_YYQU_CD"].unique())
    q_idx = {q: i for i, q in enumerate(quarters_sorted)}
    df["_Q_IDX"] = df["STDR_YYQU_CD"].map(q_idx)

    grp = df.groupby(["TRDAR_CD", "SVC_INDUTY_CD"])
    next_sales_log = grp[TARGET_LOG].shift(-1)
    next_q_idx = grp["_Q_IDX"].shift(-1)
    contiguous = (next_q_idx - df["_Q_IDX"]) == 1
    df[GROWTH_TARGET_COL] = np.where(contiguous, next_sales_log - df[TARGET_LOG], np.nan)

    # Layer 1과 동일한 원칙: 오늘 매출의 세부 분해 컬럼(SELNG 계열)은 타겟과
    # 사실상 중복이라 제외하되, 이번엔 THSMON_SELNG_AMT_LOG1P(현재 총매출수준)
    # 자체는 '평균회귀 신호'로 남겨둔다 — 위 docstring 참고.
    leak_cols = [c for c in df.columns if "SELNG" in c and c != TARGET_LOG
                 and c not in ("PREV_Q_SALES_LOG", "EXPANDING_MEAN_SALES_LOG")]
    drop_cols = set(leak_cols + EXPLICIT_DROP +
                     [TARGET_RAW, "_Q_IDX", GROWTH_TARGET_COL])
    feature_cols = [c for c in df.columns if c not in drop_cols]

    df_encoded = encode_categoricals(df.copy())
    print(f"[피처] {len(feature_cols)}개 사용 (현재매출수준 포함), 제외 {len(drop_cols)}개")
    return df_encoded[feature_cols], df[GROWTH_TARGET_COL], feature_cols, df


def split_by_quarter_growth(df: pd.DataFrame):
    quarters = sorted(df["STDR_YYQU_CD"].unique())
    holdout_t, val_t = quarters[-2], quarters[-3]
    train_ts = quarters[:-3]
    print(f"[분할] train t={train_ts[0]}~{train_ts[-1]} ({len(train_ts)}개 분기) "
          f"/ val t={val_t}(->{quarters[-2]} 성장 예측) "
          f"/ holdout t={holdout_t}(->{quarters[-1]} 성장 예측, 진짜 미래)")
    print(f"[참고] t={quarters[-1]}({quarters[-1]})는 다음 분기 실측이 아직 없어 "
          f"학습/평가엔 못 쓰고, 마지막에 '성장 후보 스코어링'에만 사용")
    return (df["STDR_YYQU_CD"].isin(train_ts),
            df["STDR_YYQU_CD"] == val_t,
            df["STDR_YYQU_CD"] == holdout_t,
            df["STDR_YYQU_CD"] == quarters[-1])


def naive_baseline_growth(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """상권x업종의 학습기간 평균 성장률로 예측(과거 평균 성장 추세가 이어진다고 가정)."""
    hist_mean = train_df.groupby(["TRDAR_CD", "SVC_INDUTY_CD"])[GROWTH_TARGET_COL].mean()
    overall_mean = train_df[GROWTH_TARGET_COL].mean()
    keys = list(zip(eval_df["TRDAR_CD"], eval_df["SVC_INDUTY_CD"]))
    return np.array([hist_mean.get(k, overall_mean) for k in keys])


def evaluate_growth(y_true: pd.Series, y_pred: np.ndarray, label: str) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rho, _ = spearmanr(y_true, y_pred)
    direction_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)))
    print(f"[{label}] MAE(log성장)={mae:.4f}  R2={r2:.4f}  "
          f"순위상관(Spearman)={rho:.4f}  방향적중률={direction_acc:.1%}")
    return {"label": label, "mae": mae, "r2": r2, "spearman": rho, "direction_acc": direction_acc}


def decile_validation(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """검증 프로토콜: 예측 성장률 십분위별 실제 성장률이 단조 증가하면 신호가
    실재한다는 근거(기획서 3장 '검증 프로토콜')."""
    tmp = pd.DataFrame({"pred": y_pred, "actual": y_true.to_numpy()})
    tmp["decile"] = pd.qcut(tmp["pred"], 10, labels=False, duplicates="drop")
    return tmp.groupby("decile").agg(
        n=("actual", "size"), mean_pred=("pred", "mean"), mean_actual=("actual", "mean")
    ).reset_index()


def main() -> None:
    if not IN_PATH.exists():
        sys.exit(f"{IN_PATH} 가 없습니다.")

    df_raw = pd.read_parquet(IN_PATH)
    print(f"[read] {len(df_raw):,}행, {len(df_raw.columns)}컬럼")

    X, y, feature_cols, df = prepare_growth(df_raw)
    train_mask, val_mask, holdout_mask, scoring_mask = split_by_quarter_growth(df)

    valid = y.notna()
    print(f"[유효 성장타겟] {valid.sum():,} / {len(y):,}행 "
          f"(분기 비연속·마지막관측 등으로 {(~valid).sum():,}행 제외)")

    train_mask, val_mask, holdout_mask = train_mask & valid, val_mask & valid, holdout_mask & valid

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_holdout, y_holdout = X[holdout_mask], y[holdout_mask]
    print(f"[크기] train={len(X_train):,} / val={len(X_val):,} / holdout={len(X_holdout):,}")

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)

    best_it = model.best_iteration
    pred_val = model.predict(X_val, iteration_range=(0, best_it + 1))
    pred_holdout = model.predict(X_holdout, iteration_range=(0, best_it + 1))

    print()
    evaluate_growth(y_val, pred_val, "검증(val)")
    gbm_result = evaluate_growth(y_holdout, pred_holdout, "GBM @ holdout(진짜 미래분기 성장)")

    baseline_pred = naive_baseline_growth(df[train_mask], df[holdout_mask])
    base_result = evaluate_growth(y_holdout, baseline_pred, "기준선(상권x업종 과거평균성장) @ holdout")

    print(f"\n[결론] GBM 순위상관 {gbm_result['spearman']:.4f} vs 기준선 {base_result['spearman']:.4f} — "
          f"{'GBM이 더 우수' if gbm_result['spearman'] > base_result['spearman'] else '기준선과 비슷하거나 열세'}")

    print("\n[검증 프로토콜: holdout 예측 성장률 십분위별 실제 성장률]")
    dec = decile_validation(y_holdout, pred_holdout)
    print(dec.to_string(index=False))
    monotonic = dec["mean_actual"].is_monotonic_increasing
    print(f"-> 단조 증가 여부: {monotonic} "
          f"({'예측 순위가 실제 성장 순위와 대체로 일치 — 신호가 실재함' if monotonic else '완전한 단조는 아니지만 전반적 추세로 판단 필요'})")

    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n[피처 중요도 Top 15 (gain 기준)]")
    print(importance.head(15).to_string())

    joblib.dump(model, MODEL_DIR / "xgb_growth_v1.joblib")
    print(f"\n모델 저장 -> {MODEL_DIR / 'xgb_growth_v1.joblib'}")

    # ---- 대시보드 "기준분기 선택" 지원: 전체 유효 분기 + 미래 스코어링을 하나로 통합 ----
    quarters_sorted = sorted(df["STDR_YYQU_CD"].unique())
    quarter_to_next = {q: quarters_sorted[i + 1] for i, q in enumerate(quarters_sorted[:-1])}

    all_mask = train_mask | val_mask | holdout_mask
    split_label = pd.Series("TRAIN", index=df.index)
    split_label[val_mask] = "VAL"
    split_label[holdout_mask] = "HOLDOUT"

    keep_cols = ["TRDAR_CD", "TRDAR_CD_NM", "SIGNGU_CD_NM", "SVC_INDUTY_CD_NM", "STDR_YYQU_CD", TARGET_RAW]
    combined = df.loc[all_mask, keep_cols].copy()
    combined["TARGET_QUARTER"] = combined["STDR_YYQU_CD"].map(quarter_to_next)
    combined["SPLIT"] = split_label[all_mask]
    combined["PRED_GROWTH_LOG"] = model.predict(X[all_mask], iteration_range=(0, best_it + 1))
    combined["ACTUAL_GROWTH_LOG"] = y[all_mask].to_numpy()

    scoring_df = df.loc[scoring_mask, keep_cols].copy()
    scoring_df["TARGET_QUARTER"] = scoring_df["STDR_YYQU_CD"].map(quarter_to_next)  # 전부 NaN(다음 분기 미관측)
    scoring_df["SPLIT"] = "FUTURE"
    scoring_df["PRED_GROWTH_LOG"] = model.predict(X[scoring_mask], iteration_range=(0, best_it + 1))
    scoring_df["ACTUAL_GROWTH_LOG"] = np.nan

    all_quarters_df = pd.concat([combined, scoring_df], ignore_index=True)

    # 저평가-성장유망 후보 판정도 분기마다(그 분기·그 업종 단면 안에서) 계산 —
    # 분기를 섞어서 백분위를 매기면 시점이 다른 상권을 잘못 비교하게 됨.
    g = all_quarters_df.groupby(["STDR_YYQU_CD", "SVC_INDUTY_CD_NM"])
    all_quarters_df["CURRENT_SALES_PCTL_IN_INDUTY"] = g[TARGET_RAW].rank(pct=True) * 100
    all_quarters_df["PRED_GROWTH_PCTL_IN_INDUTY"] = g["PRED_GROWTH_LOG"].rank(pct=True) * 100
    all_quarters_df["CANDIDATE_TYPE"] = np.where(
        (all_quarters_df["CURRENT_SALES_PCTL_IN_INDUTY"] <= 50)
        & (all_quarters_df["PRED_GROWTH_PCTL_IN_INDUTY"] >= 70)
        & (all_quarters_df[TARGET_RAW] >= MIN_SALES_FLOOR),
        "저평가-성장유망", "일반")

    all_quarters_df.to_csv(OUT_DIR / "growth_predictions_all_quarters.csv", index=False, encoding="utf-8-sig")

    latest_q = quarters_sorted[-1]
    future_candidates = all_quarters_df[(all_quarters_df["SPLIT"] == "FUTURE")
                                         & (all_quarters_df["CANDIDATE_TYPE"] == "저평가-성장유망")]
    print(f"\n[성장 후보] {latest_q} 기준(진짜 예측) 저평가-성장유망 {len(future_candidates):,}개 상권x업종 발굴")
    print("\n[저평가-성장유망 Top10 예시]")
    print(future_candidates.sort_values("PRED_GROWTH_PCTL_IN_INDUTY", ascending=False).head(10)[
        ["TRDAR_CD_NM", "SVC_INDUTY_CD_NM", "SIGNGU_CD_NM", TARGET_RAW,
         "CURRENT_SALES_PCTL_IN_INDUTY", "PRED_GROWTH_PCTL_IN_INDUTY"]].to_string(index=False))

    print(f"\n[분기별 SPLIT 분포] (대시보드가 TRAIN 구간엔 '학습에 이미 쓰임' 경고를 붙임)")
    print(all_quarters_df.groupby(["STDR_YYQU_CD", "SPLIT"]).size().unstack(fill_value=0).to_string())

    print(f"\n저장 완료 -> {OUT_DIR}")
    print("  - growth_predictions_all_quarters.csv : 전체 유효분기(TRAIN/VAL/HOLDOUT) + 미래(FUTURE) 예측·후보 통합")


if __name__ == "__main__":
    main()
