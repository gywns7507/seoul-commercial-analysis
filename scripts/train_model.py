"""
Layer 1 (기획서 3장) — Gradient Boosting 매출 예측 모델.

설계 원칙
---------
- 타겟 누수 제거: PCT_*_SELNG, AVG_TICKET, SALES_PER_STORE, SALES_PER_FLPOP 등은
  전부 타겟(당월 매출) 자체에서 계산된 파생값이라 피처로 쓰면 타겟 누수가 된다.
  인구(flpop)·경쟁(stor)·시설(fclty) 계열만 독립 예측변수로 사용한다.
- 상권 고정효과: TRDAR_CD(1,596개 상권코드)를 범주형 피처로 그대로 투입.
  트리 모델이 상권별 베이스라인 차이를 스플릿으로 흡수하게 한다.
- 계절성 통제: STDR_YYQU_CD를 YEAR(추세)와 QUARTER_NUM(1~4, 계절성)으로 분해.
- 시계열 Hold-out: 가장 최근 분기를 테스트셋으로, 그 직전 분기를 조기종료용
  검증셋으로 분리 — 둘 다 학습에 쓰지 않는다(기획서의 "미래 분기 예측 검증" 프로토콜).
- 비교 기준선: "상권x업종의 과거 평균값으로 예측"하는 단순 모델과 성능을 비교해
  GBM이 실제로 그보다 나은지 확인한다(안 나으면 모델링이 잘못된 것).

엔진: XGBoost (기획서는 LightGBM/XGBoost 둘 다 허용).
  이 개발 환경에서 LightGBM + shap.shap_interaction_values 조합이 shap 0.46/0.52
  양쪽 모두에서 내부 버그(TreeEnsemble에 'values' 속성이 채워지지 않음)로 깨져서,
  Layer 2(SHAP Interaction)까지 같은 모델로 이어가기 위해 XGBoost로 통일했다.
  범주형은 pandas 'category' dtype이 아니라 정수 코드로 직접 인코딩한다
  (xgboost 3.3.0의 category dtype 처리 자체에도 별도 버그가 있었음).

사용법:
    python scripts/train_model.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "panel_features.parquet"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
PRED_OUT = ROOT / "data" / "predictions_holdout.csv"

TARGET_LOG = "THSMON_SELNG_AMT_LOG1P"
TARGET_RAW = "THSMON_SELNG_AMT"

CATEGORICAL_FEATURES = [
    "TRDAR_CD", "SVC_INDUTY_CD", "TRDAR_SE_CD_NM", "SIGNGU_CD_NM",
    "TRDAR_CLUSTER", "QUARTER_NUM",
]

# 명시적으로 모델 입력에서 제외 — 타겟 누수 + 순수 식별자/중복 인코딩
EXPLICIT_DROP = [
    "AVG_TICKET", "SALES_PER_STORE", "SALES_PER_FLPOP",  # 타겟 파생 비율
    "TRDAR_CD_NM", "ADSTRD_CD_NM", "ADSTRD_CD", "SIGNGU_CD",  # 중복 식별자
    "SVC_INDUTY_CD_NM", "TRDAR_SE_CD",  # 범주형 코드의 이름/축약 중복
    "XCNTS_VALUE", "YDNTS_VALUE",  # TRDAR_CD와 사실상 1:1이라 정보량 없이 스플릿만 어지럽힘
    "STDR_YYQU_CD",  # YEAR/QUARTER_NUM으로 분해해서 대체
]


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """같은 상권x업종의 '이전 시점까지'의 매출 이력만 사용 — 미래 시점에 실제로
    쓸 수 있는 정보라 타겟 누수가 아니다(현재 분기 값은 절대 참조하지 않음).
    naive_baseline()이 쓰는 '전체 과거평균'과 동등한 정보를 모델에도 줘야
    공정한 비교가 된다."""
    df = df.sort_values(["TRDAR_CD", "SVC_INDUTY_CD", "STDR_YYQU_CD"]).reset_index(drop=True)
    grp = df.groupby(["TRDAR_CD", "SVC_INDUTY_CD"])[TARGET_LOG]
    df["PREV_Q_SALES_LOG"] = grp.shift(1)
    df["EXPANDING_MEAN_SALES_LOG"] = grp.transform(lambda s: s.expanding().mean().shift(1))
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """정수 코드로 직접 인코딩(pandas category dtype 미사용). 결측은 NaN 유지."""
    for c in CATEGORICAL_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[c]):
            codes = df[c].astype("category").cat.codes.astype("float64")
            df[c] = codes.replace(-1, np.nan)
        else:
            df[c] = df[c].astype("float64")
    return df


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
    df = df.copy()
    df["YEAR"] = df["STDR_YYQU_CD"].str[:4].astype(int)
    df["QUARTER_NUM"] = df["STDR_YYQU_CD"].str[4:].astype(int)
    df = add_lag_features(df)

    leak_cols = [c for c in df.columns if "SELNG" in c and c != TARGET_LOG
                 and c not in ("PREV_Q_SALES_LOG", "EXPANDING_MEAN_SALES_LOG")]
    drop_cols = set(leak_cols + EXPLICIT_DROP + [TARGET_LOG, TARGET_RAW])
    feature_cols = [c for c in df.columns if c not in drop_cols]

    df_encoded = encode_categoricals(df.copy())

    print(f"[피처] {len(feature_cols)}개 사용 (lag 2개 포함), 제외 {len(drop_cols)}개 "
          f"(타겟 누수 {len(leak_cols)}개 포함)")
    # df(원본, 사람이 읽을 문자열 컬럼 보존)는 예시 출력용으로 그대로 반환
    return df_encoded[feature_cols], df[TARGET_LOG], feature_cols, df


def split_by_quarter(df: pd.DataFrame):
    quarters = sorted(df["STDR_YYQU_CD"].unique())
    holdout_q, val_q = quarters[-1], quarters[-2]
    train_qs = quarters[:-2]
    print(f"[분할] train={train_qs[0]}~{train_qs[-1]} ({len(train_qs)}개 분기) "
          f"/ val={val_q} / holdout(진짜 미래)={holdout_q}")
    return (df["STDR_YYQU_CD"].isin(train_qs),
            df["STDR_YYQU_CD"] == val_q,
            df["STDR_YYQU_CD"] == holdout_q)


def naive_baseline(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """상권x업종의 학습기간 평균 매출(log)로 예측 — GBM이 이걸 못 이기면 의미 없음."""
    hist_mean = train_df.groupby(["TRDAR_CD", "SVC_INDUTY_CD"])[TARGET_LOG].mean()
    overall_mean = train_df[TARGET_LOG].mean()
    keys = list(zip(eval_df["TRDAR_CD"], eval_df["SVC_INDUTY_CD"]))
    return np.array([hist_mean.get(k, overall_mean) for k in keys])


def evaluate(y_true_log: pd.Series, y_pred_log: np.ndarray, label: str) -> dict:
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(np.clip(y_pred_log, a_min=None, a_max=30))  # overflow 방지
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    mae_raw = mean_absolute_error(y_true, y_pred)
    mape = (np.abs((y_true - y_pred) / y_true.replace(0, np.nan))).median() * 100
    r2 = r2_score(y_true_log, y_pred_log)
    print(f"[{label}] RMSE(log)={rmse_log:.4f}  R2(log)={r2:.4f}  "
          f"MAE(원)={mae_raw:,.0f}  중앙값 MAPE={mape:.1f}%")
    return {"label": label, "rmse_log": rmse_log, "r2_log": r2, "mae_raw": mae_raw, "mape": mape}


def main() -> None:
    if not IN_PATH.exists():
        sys.exit(f"{IN_PATH} 가 없습니다. 먼저 scripts/feature_engineering.py를 실행하세요.")

    df = pd.read_parquet(IN_PATH)
    print(f"[read] {len(df):,}행, {len(df.columns)}컬럼")

    X, y, feature_cols, df = prepare(df)  # prepare()가 정렬/lag 추가한 df로 교체됨
    train_mask, val_mask, holdout_mask = split_by_quarter(df)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_holdout, y_holdout = X[holdout_mask], y[holdout_mask]
    print(f"[크기] train={len(X_train):,} / val={len(X_val):,} / holdout={len(X_holdout):,}")

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=2000,
        learning_rate=0.03,
        max_depth=7,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )

    best_it = model.best_iteration
    pred_holdout = model.predict(X_holdout, iteration_range=(0, best_it + 1))
    pred_val = model.predict(X_val, iteration_range=(0, best_it + 1))

    print()
    evaluate(y_val, pred_val, "검증(val, 조기종료용)")
    gbm_result = evaluate(y_holdout, pred_holdout, "GBM @ holdout(진짜 미래분기)")

    baseline_pred = naive_baseline(df[train_mask], df[holdout_mask])
    base_result = evaluate(y_holdout, baseline_pred, "기준선(상권x업종 과거평균) @ holdout")

    lift = (1 - gbm_result["mae_raw"] / base_result["mae_raw"]) * 100
    print(f"\n[결론] GBM이 단순 과거평균 대비 MAE {lift:+.1f}% "
          f"{'개선' if lift > 0 else '악화'}")

    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n[피처 중요도 Top 15 (gain 기준)]")
    print(importance.head(15).to_string())

    joblib.dump(model, MODEL_DIR / "xgb_v1.joblib")

    holdout_out = df.loc[holdout_mask, ["TRDAR_CD", "TRDAR_CD_NM", "SIGNGU_CD_NM",
                                          "SVC_INDUTY_CD_NM", "STDR_YYQU_CD", TARGET_RAW]].copy()
    holdout_out["PRED_LOG"] = pred_holdout
    holdout_out["PRED_AMT"] = np.expm1(pred_holdout)
    holdout_out.to_csv(PRED_OUT, index=False, encoding="utf-8-sig")
    print(f"\n모델 저장 -> {MODEL_DIR / 'xgb_v1.joblib'}")
    print(f"holdout 예측 결과 저장 -> {PRED_OUT}")


if __name__ == "__main__":
    main()
