"""
대시보드(Streamlit)용 무거운 계산을 미리 끝내서 CSV로 저장한다.

대시보드는 이 스크립트가 만든 data/dashboard/*.csv만 읽는다 — 이유는 두 가지.
1) partial dependence / H-statistic 재계산은 몇십 초~몇 분 걸려서(discover_3way.py의
   층화 SHAP이 처음엔 2분 넘게 걸려 타임아웃난 전례가 있다, decisions.md 참고)
   Streamlit 위젯을 만질 때마다 다시 돌리면 데모가 버벅인다.
2) 발굴(discover_interactions.py 등)에 쓴 표본·시드와 100% 같은 값을 보여줘야
   "리포트에 적힌 숫자"와 "대시보드에 뜨는 숫자"가 어긋나지 않는다.

사용법:
    python scripts/precompute_dashboard_data.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover_interactions import grid_for, partial_dependence_1d, partial_dependence_grid  # noqa: E402
from layer3_validate import CONDITION_FEATURES, CONFOUND_FEATURES  # noqa: E402
from train_model import TARGET_RAW, evaluate, naive_baseline, prepare, split_by_quarter  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
RELM_PATH = ROOT / "data" / "raw" / "relm.csv"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "data" / "dashboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HSTAT_SAMPLE_N = 800
PDP_GRID_SIZE = 10

CODE_COLS = ["SVC_INDUTY_CD", "TRDAR_SE_CD_NM", "SIGNGU_CD_NM"]

# Layer 3 교란 통제까지 통과한 확정 후보 4개(NET_ENTRY_RATE 쌍은 H 0.079->0.022로
# 꺼져서 제외 — decisions.md "Layer 3" 항목 참고).
CONFIRMED_PAIRS = [
    ("SVC_INDUTY_CD", "FRC_STOR_CO"),
    ("TRDAR_SE_CD_NM", "FRC_STOR_CO"),
    ("SVC_INDUTY_CD", "SIMILR_INDUTY_STOR_CO"),
    ("TRDAR_SE_CD_NM", "SVC_INDUTY_CD"),
]
DROPPED_PAIR = ("SIMILR_INDUTY_STOR_CO", "NET_ENTRY_RATE")

TRIPLE_3WAY = ("SVC_INDUTY_CD", "SIMILR_INDUTY_STOR_CO", "TRDAR_SE_CD_NM")


def code_maps(df_sorted: pd.DataFrame) -> dict:
    """encode_categoricals()가 만든 코드 <-> 원래 라벨 매핑을 그대로 복원.
    astype('category')는 결정적으로(항상 정렬된 유니크값 순서로) 코드를 매기므로
    train_model.encode_categoricals()와 동일한 연산을 다시 해도 같은 매핑이 나온다."""
    maps = {}
    for c in CODE_COLS:
        cat = df_sorted[c].astype("category")
        maps[c] = dict(enumerate(cat.cat.categories))

    # SVC_INDUTY_CD는 업종 코드("CS100001") 자체라 사람이 못 읽는다 —
    # 같은 행에 붙어있는 SVC_INDUTY_CD_NM(업종명)으로 한 번 더 치환한다.
    induty_name = (
        df_sorted.drop_duplicates("SVC_INDUTY_CD")
        .set_index("SVC_INDUTY_CD")["SVC_INDUTY_CD_NM"]
    )
    maps["SVC_INDUTY_CD"] = {
        code: induty_name.get(raw, raw) for code, raw in maps["SVC_INDUTY_CD"].items()
    }
    return maps


def decode(col: str, value, maps: dict):
    if col in maps:
        code = int(round(value))
        return maps[col].get(code, f"(코드 {code})")
    return round(float(value), 4)


def build_model_comparison(df_sorted, X, y, train_mask, val_mask, holdout_mask):
    print("[1/5] 모델 비교(주효과 전용 vs 정식 모델) holdout 예측 저장 중...")
    full_model = joblib.load(MODEL_DIR / "xgb_v1.joblib")
    main_model = joblib.load(MODEL_DIR / "xgb_main_effect_only.joblib")

    X_holdout, y_holdout = X[holdout_mask], y[holdout_mask]
    pred_full = full_model.predict(X_holdout)
    pred_main = main_model.predict(X_holdout, iteration_range=(0, main_model.best_iteration + 1))

    out = df_sorted.loc[holdout_mask, [
        "TRDAR_CD", "TRDAR_CD_NM", "SIGNGU_CD_NM", "TRDAR_SE_CD_NM",
        "SVC_INDUTY_CD_NM", "STDR_YYQU_CD", TARGET_RAW,
    ]].copy()
    out["PRED_FULL_AMT"] = np.expm1(pred_full)
    out["PRED_MAIN_AMT"] = np.expm1(np.clip(pred_main, a_min=None, a_max=30))
    out["ERR_FULL_ABS"] = (out["PRED_FULL_AMT"] - out[TARGET_RAW]).abs()
    out["ERR_MAIN_ABS"] = (out["PRED_MAIN_AMT"] - out[TARGET_RAW]).abs()
    out["ERR_FULL_PCT"] = out["ERR_FULL_ABS"] / out[TARGET_RAW].replace(0, np.nan) * 100
    out["ERR_MAIN_PCT"] = out["ERR_MAIN_ABS"] / out[TARGET_RAW].replace(0, np.nan) * 100
    out.to_csv(OUT_DIR / "model_comparison_holdout.csv", index=False, encoding="utf-8-sig")

    r_main = evaluate(y_holdout, pred_main, "주효과 전용")
    r_full = evaluate(y_holdout, pred_full, "정식(상호작용) 모델")
    baseline_pred = naive_baseline(df_sorted[train_mask], df_sorted[holdout_mask])
    r_base = evaluate(y_holdout, baseline_pred, "기준선(상권x업종 과거평균)")
    summary = pd.DataFrame([
        {"model": "기준선(상권x업종 과거평균)", "mae_raw": r_base["mae_raw"], "r2_log": r_base["r2_log"]},
        {"model": "주효과 전용(depth=1, 상호작용 불가)", "mae_raw": r_main["mae_raw"], "r2_log": r_main["r2_log"]},
        {"model": "정식 모델(상호작용 포함)", "mae_raw": r_full["mae_raw"], "r2_log": r_full["r2_log"]},
    ])
    summary.to_csv(OUT_DIR / "model_comparison_summary.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(out):,}행 저장")


def build_pdp_grids(X, discover_mask, maps):
    print("[2/5] 확정 후보 4쌍 partial dependence grid 계산 중 (몇 분 걸릴 수 있음)...")
    model = joblib.load(MODEL_DIR / "xgb_v1.joblib")
    rng = np.random.default_rng(42)
    pool_idx = X[discover_mask].index
    sample_idx = rng.choice(pool_idx, size=min(HSTAT_SAMPLE_N, len(pool_idx)), replace=False)
    X_sample = X.loc[sample_idx]

    rows = []
    for pi, (a, b) in enumerate(CONFIRMED_PAIRS):
        print(f"   ({pi+1}/{len(CONFIRMED_PAIRS)}) {a} x {b}")
        ga = grid_for(X_sample[a], a, size=PDP_GRID_SIZE)
        gb = grid_for(X_sample[b], b, size=PDP_GRID_SIZE)
        surface = partial_dependence_grid(model, X_sample, a, b, ga, gb)
        for i, va in enumerate(ga):
            for j, vb in enumerate(gb):
                rows.append({
                    "pair": f"{a}__{b}", "feature_a": a, "feature_b": b,
                    "a_value": decode(a, va, maps), "b_value": decode(b, vb, maps),
                    "pred_sales_amt": float(np.expm1(surface[i, j])),
                })
    pdp_df = pd.DataFrame(rows)
    pdp_df.to_csv(OUT_DIR / "pdp_grids.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(pdp_df):,}행 저장")


def build_3way_breakdown(X, df_sorted, discover_mask, maps):
    """관광특구처럼 표본이 원래 작은 그룹(발굴기간 기준 20~30건)이 랜덤
    800행 샘플에서 통째로 빠지면 안 되므로, 그룹별로 발굴기간 전체에서
    직접 마스킹해 뽑는다 — 작은 그룹은 있는 대로 다 쓰고, 큰 그룹만 3,000행으로
    캡을 씌운다(decisions.md 2026-07-14 "관광특구 소표본" 항목과 동일한 원칙)."""
    print("[3/5] 3-way 확정 후보 층화 분해(그룹별 매출 프로필) 저장 중...")
    model = joblib.load(MODEL_DIR / "xgb_v1.joblib")
    a, b, c = TRIPLE_3WAY
    rng = np.random.default_rng(42)

    ref_pool_idx = X[discover_mask].index
    ref_sample_idx = rng.choice(ref_pool_idx, size=min(HSTAT_SAMPLE_N, len(ref_pool_idx)), replace=False)
    ga = grid_for(X.loc[ref_sample_idx, a], a, size=6)
    gb = grid_for(X.loc[ref_sample_idx, b], b, size=6)

    rows = []
    for gv in sorted(df_sorted.loc[discover_mask, c].dropna().unique()):
        grp_mask = discover_mask & (df_sorted[c] == gv)
        n_total = int(grp_mask.sum())
        X_grp = X[grp_mask]
        if len(X_grp) > 3000:
            X_grp = X_grp.loc[rng.choice(X_grp.index, size=3000, replace=False)]
        if len(X_grp) < 5:
            continue
        surface = partial_dependence_grid(model, X_grp, a, b, ga, gb)
        pd_a = partial_dependence_1d(model, X_grp, a, ga)
        pd_b = partial_dependence_1d(model, X_grp, b, gb)
        mean_pred = model.predict(X_grp).mean()
        h2_num = np.sum((surface - pd_a[:, None] - pd_b[None, :] + mean_pred) ** 2)
        h2_den = np.sum((surface - mean_pred) ** 2)
        h_local = float(np.sqrt(h2_num / h2_den)) if h2_den > 0 else 0.0
        rows.append({
            "group_feature": c, "group_value": gv,
            "n_sample_total": n_total, "n_used_for_h": len(X_grp),
            "local_h_statistic": h_local,
            "mean_pred_sales_amt": float(np.expm1(mean_pred)),
        })
    out = pd.DataFrame(rows).sort_values("local_h_statistic", ascending=False)
    out.to_csv(OUT_DIR / "threeway_breakdown.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(out):,}행 저장 ({c} 그룹별)")


def build_layer3_r2_summary(X, y, discover_mask):
    """layer3_validate.py가 이미 학습해 저장해 둔 교란변수 전용 모델 /
    잔차 재설명 모델을 다시 불러와 예측만 재실행한다(재학습 없음, layer3_validate.py
    part2와 완전히 같은 연산 순서로 R2를 재현)."""
    print("[5/5] Layer 3 교란통제 R2 요약 저장 중...")
    confound_model = joblib.load(MODEL_DIR / "xgb_confound_only.joblib")
    condition_model = joblib.load(MODEL_DIR / "xgb_condition_on_residual.joblib")

    X_confound = X.loc[discover_mask, CONFOUND_FEATURES]
    pred_confound = confound_model.predict(
        X_confound, iteration_range=(0, confound_model.best_iteration + 1)
    )
    r2_confound = r2_score(y[discover_mask], pred_confound)

    residual = y[discover_mask].values - pred_confound
    X_condition = X.loc[discover_mask, CONDITION_FEATURES]
    pred_resid = condition_model.predict(X_condition)
    r2_condition = r2_score(residual, pred_resid)

    out = pd.DataFrame([
        {"stage": "① 교란변수 전용(상권+시기) 모델", "r2": r2_confound,
         "desc": "그 상권x그 시기라서 원래 그런 매출 수준으로 설명되는 비율"},
        {"stage": "② 조건 피처가 잔차를 재설명", "r2": r2_condition,
         "desc": "동네/시기로 설명 안 되는, 조건 자체의 효과로 남는 비율"},
    ])
    out.to_csv(OUT_DIR / "layer3_r2_summary.csv", index=False, encoding="utf-8-sig")
    print(f"   -> R2(교란전용)={r2_confound:.4f}, R2(잔차재설명)={r2_condition:.4f}")


def build_map_data(df_sorted, holdout_mask):
    print("[4/5] 상권 지도용 좌표·요약 통계 저장 중...")
    relm = pd.read_csv(RELM_PATH, encoding="utf-8-sig")
    relm["TRDAR_CD"] = relm["TRDAR_CD"].astype(str)
    relm = relm.drop_duplicates(subset=["TRDAR_CD"])[
        ["TRDAR_CD", "TRDAR_SE_CD_NM", "XCNTS_VALUE", "YDNTS_VALUE", "SIGNGU_CD_NM", "ADSTRD_CD_NM"]
    ]
    transformer = Transformer.from_crs("EPSG:5181", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(relm["XCNTS_VALUE"].values, relm["YDNTS_VALUE"].values)
    relm["lon"] = lon
    relm["lat"] = lat

    latest_q = df_sorted["STDR_YYQU_CD"].max()
    recent = df_sorted[df_sorted["STDR_YYQU_CD"] == latest_q]
    agg = recent.groupby("TRDAR_CD").agg(
        avg_sales_amt=(TARGET_RAW, "mean"),
        total_sales_amt=(TARGET_RAW, "sum"),
        n_induty=("SVC_INDUTY_CD_NM", "nunique"),
        frc_stor_co=("FRC_STOR_CO", "mean"),
        similr_induty_stor_co=("SIMILR_INDUTY_STOR_CO", "mean"),
        cluster=("TRDAR_CLUSTER", "first"),
    ).reset_index()

    out = relm.merge(agg, on="TRDAR_CD", how="inner")
    out.to_csv(OUT_DIR / "map_data.csv", index=False, encoding="utf-8-sig")
    print(f"   -> {len(out):,}개 상권 좌표 저장 (기준분기 {latest_q})")


def main() -> None:
    df_full = pd.read_parquet(PANEL_PATH)
    X, y, feature_cols, df_sorted = prepare(df_full)
    train_mask, val_mask, holdout_mask = split_by_quarter(df_sorted)
    discover_mask = train_mask | val_mask
    maps = code_maps(df_sorted)

    build_model_comparison(df_sorted, X, y, train_mask, val_mask, holdout_mask)
    build_pdp_grids(X, discover_mask, maps)
    build_3way_breakdown(X, df_sorted, discover_mask, maps)
    build_map_data(df_sorted, holdout_mask)
    build_layer3_r2_summary(X, y, discover_mask)

    print(f"\n완료 -> {OUT_DIR}")


if __name__ == "__main__":
    main()
