"""panel_features.parquet(147컬럼, 202MB — 파이프라인·오프라인 분석 스크립트 전용)에서
대시보드가 실제로 읽는 컬럼만 골라 경량 버전을 만든다. git/Streamlit Cloud 배포는 이
경량 버전만 쓴다 — GitHub 100MB 파일 한도를 넘지 않으면서 Git LFS 없이도 커밋 가능하게
하기 위해서다(decisions.md 2026-07-23 결정 참고). 원본 panel_features.parquet은
계속 로컬에만 두고 파이프라인 재현·다른 분석 스크립트(rank_top_bottom.py 등)에 쓴다.

실행 (panel_features.parquet 재생성 후 항상 다시 실행):
    python scripts/build_dashboard_panel.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = ROOT / "data" / "panel_features.parquet"
DST_PATH = ROOT / "data" / "panel_features_dashboard.parquet"

# dashboard/data_loader.py의 load_panel_features()가 쓰는 컬럼과 동일 — 개요 탭 매출·
# 점포수 추이, 지역↔업종 순위, Tab2의 즉석 재계산(분기선택/전체기간) 전부 이 목록이면 충분하다.
DASHBOARD_COLUMNS = [
    "TRDAR_CD", "TRDAR_CD_NM", "SIGNGU_CD_NM", "ADSTRD_CD_NM", "SVC_INDUTY_CD_NM",
    "TRDAR_SE_CD_NM", "TRDAR_CLUSTER", "STDR_YYQU_CD", "THSMON_SELNG_AMT",
    "TOT_FLPOP_CO", "PCT_ML_FLPOP",
    "PCT_AGRDE_10_FLPOP", "PCT_AGRDE_20_FLPOP", "PCT_AGRDE_30_FLPOP",
    "PCT_AGRDE_40_FLPOP", "PCT_AGRDE_50_FLPOP", "PCT_AGRDE_60_ABOVE_FLPOP",
    "PCT_TMZON_17_21_FLPOP", "PCT_TMZON_21_24_FLPOP", "FLPOP_WKEND_RATIO",
    "FCLTY_DENSITY", "VIATR_FCLTY_CO", "SUBWAY_STATN_CO", "BUS_STTN_CO",
    "SIMILR_INDUTY_STOR_CO", "STOR_CO", "FRC_STOR_CO", "FRC_RATIO",
    "COMPETITION_SHARE", "NET_ENTRY_RATE", "OPBIZ_RT", "CLSBIZ_RT", "STOR_PER_1K_FLPOP",
]

if __name__ == "__main__":
    df = pd.read_parquet(SRC_PATH, columns=DASHBOARD_COLUMNS)
    df.to_parquet(DST_PATH, compression="zstd")
    src_mb = SRC_PATH.stat().st_size / 1e6
    dst_mb = DST_PATH.stat().st_size / 1e6
    print(f"{SRC_PATH.name}: {src_mb:.1f}MB (147컬럼) -> {DST_PATH.name}: "
          f"{dst_mb:.1f}MB ({len(DASHBOARD_COLUMNS)}컬럼, {df.shape[0]:,}행)")
