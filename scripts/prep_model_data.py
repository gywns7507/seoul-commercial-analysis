"""
data/panel.parquet(원본 조인 결과)를 모델링용 데이터로 가공한다.

2026-07-14 decisions.md에서 확정한 처리 방침:
  1. 결측치(집객시설 관련 42컬럼, 62개 상권)  -> 그대로 NaN 유지.
     LightGBM/XGBoost가 스플릿 방향을 학습해 네이티브로 처리한다.
     0으로 채우면 "시설이 확실히 0개"라는 잘못된 확신을 주입하게 된다.
  2. 거의-상수 컬럼(ARPRT_CO, RLROAD_STATN_CO) -> 드롭.
     RLROAD_STATN_CO는 결측 아닌 행 전부 0(분산 0), ARPRT_CO도 460,329행 중
     75행만 다른 값이라 사실상 마찬가지. 극희소 이진변수는 실제 정보량보다
     가짜 상호작용을 만들 위험이 크다.
  3. 극단적 왜도(매출 타겟) -> THSMON_SELNG_AMT를 log1p 변환한 컬럼을 추가.
     원본 컬럼은 보존하고, 모델링엔 log 컬럼을 쓴 뒤 exp로 되돌려 해석한다.
     회귀 손실(MSE)이 극단치에 지배당해 "평범한 상권"을 못 배우는 걸 방지.
  4. IQR 이상치 -> 제거/캡핑하지 않는다.
     매출 붕괴/폭증 극단치 자체가 이 프로젝트가 찾으려는 신호이므로 원본 유지.
  5. 희소 업종(고시원 14행) -> 원본 행은 유지하되, Layer 2(SHAP·H-statistic
     발굴) 단계에서 업종별 최소 표본수(MIN_INDUTY_SAMPLE_N) 미만은 "발굴된
     조합"으로 보고하지 않는다. 이 스크립트는 그 기준을 적용할 헬퍼만 제공.

사용법:
    python scripts/prep_model_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel.parquet"
OUT_PATH = ROOT / "data" / "panel_model.parquet"

# 결정 2: 드롭할 거의-상수 컬럼
DROP_COLUMNS = ["ARPRT_CO", "RLROAD_STATN_CO"]

# 결정 3: log1p 변환할 타겟
TARGET_COL = "THSMON_SELNG_AMT"
TARGET_LOG_COL = "THSMON_SELNG_AMT_LOG1P"

# 결정 5: Layer 2 발굴 리포팅 시 적용할 업종별 최소 표본수
# (여기서 행을 드롭하진 않는다 — 나중에 SHAP/H-statistic 결과를 이 함수로 걸러낸다)
MIN_INDUTY_SAMPLE_N = 100


def filter_by_min_support(df: pd.DataFrame, group_col: str = "SVC_INDUTY_CD_NM",
                           min_n: int = MIN_INDUTY_SAMPLE_N) -> pd.DataFrame:
    """Layer 2에서 '발굴된 조합'을 리포트하기 전에 호출.
    표본이 min_n 미만인 그룹(업종 등)은 통계적으로 신뢰하기 어려우므로 제외한다."""
    counts = df[group_col].value_counts()
    keep = counts[counts >= min_n].index
    dropped = counts[counts < min_n]
    if len(dropped):
        print(f"[filter_by_min_support] {group_col} 기준 {len(dropped)}개 그룹 제외 "
              f"(표본 {min_n}건 미만): {dropped.to_dict()}")
    return df[df[group_col].isin(keep)]


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다. 먼저 scripts/build_panel.py를 실행하세요.")

    df = pd.read_parquet(PANEL_PATH)
    print(f"[read] panel: {len(df):,}행, {len(df.columns)}컬럼")

    # 결정 2: 거의-상수 컬럼 드롭
    existing = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=existing)
    print(f"[drop] {existing} 제거 -> {len(df.columns)}컬럼 남음")

    # 결정 3: 타겟 log1p 변환 (원본 컬럼 보존)
    df[TARGET_LOG_COL] = np.log1p(df[TARGET_COL])
    print(f"[transform] {TARGET_COL} -> {TARGET_LOG_COL} 추가 "
          f"(원본 skew={df[TARGET_COL].skew():.2f} -> log skew={df[TARGET_LOG_COL].skew():.2f})")

    # 결정 1, 4: 결측치·이상치는 그대로 둠 (변경 없음, 의도적으로 아무 처리 안 함)

    # 결정 5는 여기서 행을 지우지 않음 — filter_by_min_support()는 Layer 2에서 호출할 것.
    sparse = df["SVC_INDUTY_CD_NM"].value_counts()
    sparse = sparse[sparse < MIN_INDUTY_SAMPLE_N]
    if len(sparse):
        print(f"[참고] 업종 {len(sparse)}개가 표본 {MIN_INDUTY_SAMPLE_N}건 미만 "
              f"(원본엔 유지, Layer 2 리포팅 시 filter_by_min_support()로 제외 예정): "
              f"{sparse.to_dict()}")

    df.to_parquet(OUT_PATH, index=False)
    print(f"\n저장 완료 -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f}MB)")


if __name__ == "__main__":
    main()
