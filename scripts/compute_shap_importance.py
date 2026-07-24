"""
대시보드 "Top10/Bottom10 & 요인" 탭 맨 위에 붙일 "AI 모델 기준 요인 중요도(SHAP)".

기존 rank_top_bottom.py의 특성 대조는 "매출 상위 10 vs 하위 10"이라는 극단값만
비교한다(표준화 효과크기). 이 스크립트는 다른 관점을 준다 — 이미 검증이 끝난
Layer1 모델(models/xgb_v1.joblib)이 실제로 어떤 피처에 얼마나 의존해서 매출을
예측했는지를, 그 업종×자치구 데이터 전체에 대한 평균 절대 SHAP 기여도로 잰다.
극단 대조가 아니라 분포 전체 기준이라 Top/Bottom 대조와 순서가 다를 수 있다.

절차
----
1. train_model.py의 prepare()로 전체 패널(460,329행)을 학습 때와 동일하게
   인코딩한다(lag 피처 포함, 타겟 누수 컬럼 제외). discover_interactions.py와
   달리 hold-out을 따로 떼지 않는다 — 여기는 새 요인 조합을 "발견"해서 주장하는
   단계가 아니라 이미 검증이 끝난 모델의 동작을 있는 그대로 서술하는 단계라,
   가능한 많은 업종×자치구 조합의 표본을 확보하는 쪽이 더 유용하다.
2. shap.TreeExplainer(model).shap_values(X)로 행 단위 단일 피처 SHAP 기여도를
   계산한다 — discover_interactions.py의 shap_interaction_values()(피처쌍,
   O(피처^2))보다 계산량이 훨씬 가벼워 표본을 뽑지 않고 전체 데이터에 바로
   적용할 수 있다.
3. discover_interactions.py가 이미 정의한 EXCLUDE_FROM_DISCOVERY(lag/시간분해
   기계적 피처 + 다중공선성 있는 인구 절대량, decisions.md 2026-07-14 결정)를
   그대로 재사용해 "해석 가능한 요인"만 남긴다. 추가로 TRDAR_CD(상권코드 고정
   효과 — 해석 불가능한 식별자)와 SVC_INDUTY_CD·SIGNGU_CD_NM(이미 선택 필터
   자체라 "이 업종·자치구에 큰 영향을 미치는 요인은 이 업종·자치구다"라는
   자명한 순환정보)도 제외한다.
4. (업종, 자치구) 쌍별 |SHAP| 평균 + 표본 수(n_cells)를 저장한다. "전체"
   업종(업종 무관 전체) 행도 별도로 만들어 대시보드가 업종=전체 선택 시에도
   바로 읽게 한다. 자치구를 여러 개 선택하거나 필터를 안 거는 경우는, 대시보드가
   이 표의 n_cells를 가중치로 즉석에서 재평균한다 — 그래서 굳이 자치구 조합별로
   더 잘게 나눠 저장할 필요는 없다(무거운 SHAP 계산만 배치로 끝내고, 가벼운
   가중평균은 다른 탭들과 동일하게 대시보드가 즉석에서 처리).

사용법:
    python scripts/compute_shap_importance.py
"""

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import prepare  # noqa: E402
from discover_interactions import EXCLUDE_FROM_DISCOVERY  # noqa: E402

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel_features.parquet"
MODEL_PATH = ROOT / "models" / "xgb_v1.joblib"
OUT_DIR = ROOT / "data" / "importance"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 그룹핑 키 자체(이미 선택 필터라 "요인"으로 보여줘봤자 자명함) + 상권 고정효과
# (해석 불가능한 식별자)는 EXCLUDE_FROM_DISCOVERY에 더해 추가로 제외한다.
EXTRA_EXCLUDE = {"TRDAR_CD", "SVC_INDUTY_CD", "SIGNGU_CD_NM"}


def main() -> None:
    if not PANEL_PATH.exists() or not MODEL_PATH.exists():
        sys.exit("panel_features.parquet 또는 xgb_v1.joblib이 없습니다. 이전 단계를 먼저 실행하세요.")

    df_full = pd.read_parquet(PANEL_PATH)
    X, y, feature_cols, df_sorted = prepare(df_full)
    print(f"[read] {len(X):,}행, {len(feature_cols)}피처")

    model = joblib.load(MODEL_PATH)

    interpretable = [c for c in feature_cols if c not in EXCLUDE_FROM_DISCOVERY and c not in EXTRA_EXCLUDE]
    print(f"[필터] 기계적/고정효과/그룹핑키 제외 후 해석 가능한 요인 {len(interpretable)}개")

    t0 = time.time()
    explainer = shap.TreeExplainer(model)
    print("[SHAP] 전체 데이터 shap_values 계산 중 (상호작용이 아닌 단일 피처 기여도라 훨씬 가볍습니다)...")
    shap_values = explainer.shap_values(X)
    print(f"[SHAP] 완료 ({time.time() - t0:.0f}초)")

    abs_shap = pd.DataFrame(np.abs(shap_values), columns=feature_cols, index=X.index)[interpretable]
    keyed = pd.concat([df_sorted[["SVC_INDUTY_CD_NM", "SIGNGU_CD_NM"]], abs_shap], axis=1)
    keyed = keyed.rename(columns={"SVC_INDUTY_CD_NM": "label"})

    agg_spec = {"n_cells": ("label", "size"), **{c: (c, "mean") for c in interpretable}}
    per_induty_signgu = keyed.groupby(["label", "SIGNGU_CD_NM"]).agg(**agg_spec).reset_index()

    overall_keyed = keyed.drop(columns="label").assign(label="전체")
    per_signgu_overall = overall_keyed.groupby(["label", "SIGNGU_CD_NM"]).agg(**agg_spec).reset_index()

    out = pd.concat([per_induty_signgu, per_signgu_overall], ignore_index=True)
    out_path = OUT_DIR / "shap_importance_by_induty_signgu.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료 -> {out_path} ({len(out):,}행)")

    sample = out[(out["label"] == "PC방") & (out["SIGNGU_CD_NM"] == "강남구")]
    if len(sample):
        row = sample.iloc[0]
        top10 = row[interpretable].sort_values(ascending=False).head(10)
        print(f"\n[스팟체크] 강남구 PC방 (n={int(row['n_cells'])}셀) 요인 중요도 Top10")
        print(top10.to_string())


if __name__ == "__main__":
    main()
