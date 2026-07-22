"""
분석용 패널(data/panel.parquet)에 대한 기본 EDA.

확인 항목:
  1. 기본 정보 (shape, dtype, 메모리)
  2. 중복행
  3. 결측치 (컬럼별 %)
  4. 상수/거의-상수 컬럼 (분산 0에 가까운 컬럼 — 피처로 쓸모없음)
  5. 수치형 기술통계 (describe + 왜도)
  6. 이상치 (IQR 기준 컬럼별 비율)
  7. 핵심 범주형 분포 (상권구분, 분기, 업종 top/bottom)

결과는 콘솔에 요약 출력하고, 상세 표는 data/eda_report/ 에 CSV로 저장한다.

사용법:
    py scripts/eda.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PANEL_PATH = ROOT / "data" / "panel.parquet"
OUT_DIR = ROOT / "data" / "eda_report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEY = ["TRDAR_CD", "STDR_YYQU_CD", "SVC_INDUTY_CD"]

# 값이 존재하면 사실상 항상 코드/식별자인 컬럼 — 통계 대상에서 제외
ID_LIKE_SUFFIXES = ("_CD", "_CD_NM")


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def numeric_columns(df: pd.DataFrame) -> list[str]:
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in cols if not c.endswith(ID_LIKE_SUFFIXES)]


def basic_info(df: pd.DataFrame) -> None:
    section("1. 기본 정보")
    print(f"행 수: {len(df):,}  /  컬럼 수: {len(df.columns)}")
    print(f"메모리 사용량: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    dtype_counts = df.dtypes.value_counts()
    print("\n타입별 컬럼 수:")
    print(dtype_counts.to_string())


def duplicate_check(df: pd.DataFrame) -> None:
    section("2. 중복행 체크")
    dup_key = df.duplicated(subset=KEY).sum()
    dup_full = df.duplicated().sum()
    print(f"기본키({'+'.join(KEY)}) 중복: {dup_key:,}건")
    print(f"완전 중복행(모든 컬럼 동일): {dup_full:,}건")


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    section("3. 결측치")
    miss = df.isna().sum()
    pct = (miss / len(df) * 100).round(3)
    report = pd.DataFrame({"missing_count": miss, "missing_pct": pct})
    report = report[report["missing_count"] > 0].sort_values("missing_pct", ascending=False)
    if report.empty:
        print("결측치 있는 컬럼 없음.")
    else:
        print(f"결측치 있는 컬럼 {len(report)}개 (상위 15개):")
        print(report.head(15).to_string())
    report.to_csv(OUT_DIR / "missing_report.csv", encoding="utf-8-sig")
    return report


def near_constant_columns(df: pd.DataFrame, cols: list[str], threshold: float = 0.99) -> list[str]:
    section("4. 상수/거의-상수 컬럼")
    flagged = []
    for c in cols:
        top_share = df[c].value_counts(normalize=True, dropna=False).iloc[0]
        if top_share >= threshold:
            flagged.append((c, round(top_share * 100, 2), df[c].mode(dropna=False).iloc[0]))
    if flagged:
        print(f"단일 값이 {threshold*100:.0f}% 이상을 차지하는 컬럼 {len(flagged)}개:")
        for c, share, val in flagged:
            print(f"  {c:30s} {share:6.2f}%가 값={val}")
    else:
        print("해당 없음.")
    return [c for c, _, _ in flagged]


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    section("5. 수치형 기술통계 (describe + 왜도)")
    desc = df[cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    desc["skew"] = df[cols].skew()
    desc = desc.round(2)
    print("왜도(skew) 상위 10개 컬럼 (분포가 가장 비대칭):")
    print(desc.sort_values("skew", ascending=False)[["mean", "50%", "max", "skew"]].head(10).to_string())
    desc.to_csv(OUT_DIR / "numeric_describe.csv", encoding="utf-8-sig")
    return desc


def outlier_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    section("6. 이상치 (IQR 1.5배 기준)")
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((df[c] < lo) | (df[c] > hi)).sum()
        rows.append({"column": c, "iqr_low": lo, "iqr_high": hi,
                     "n_outliers": n_out, "pct_outliers": round(n_out / len(df) * 100, 2)})
    report = pd.DataFrame(rows).sort_values("pct_outliers", ascending=False)
    print("이상치 비율 상위 10개 컬럼:")
    print(report.head(10).to_string(index=False))
    report.to_csv(OUT_DIR / "outlier_report.csv", index=False, encoding="utf-8-sig")
    return report


def categorical_snapshot(df: pd.DataFrame) -> None:
    section("7. 핵심 범주형 분포")
    print("상권구분:")
    print(df["TRDAR_SE_CD_NM"].value_counts().to_string())
    print(f"\n분기 수: {df['STDR_YYQU_CD'].nunique()}개 "
          f"({df['STDR_YYQU_CD'].min()} ~ {df['STDR_YYQU_CD'].max()})")
    print(f"\n업종(SVC_INDUTY_CD_NM) 수: {df['SVC_INDUTY_CD_NM'].nunique()}개")
    print("업종 빈도 하위 5개 (희소 업종 — 학습 샘플 부족 주의):")
    print(df["SVC_INDUTY_CD_NM"].value_counts().tail(5).to_string())
    print(f"\n상권코드(TRDAR_CD) 수: {df['TRDAR_CD'].nunique()}개")


def main() -> None:
    if not PANEL_PATH.exists():
        sys.exit(f"{PANEL_PATH} 가 없습니다. 먼저 scripts/build_panel.py를 실행하세요.")

    df = pd.read_parquet(PANEL_PATH)
    cols = numeric_columns(df)

    basic_info(df)
    duplicate_check(df)
    missing_report(df)
    near_constant_columns(df, cols)
    numeric_summary(df, cols)
    outlier_report(df, cols)
    categorical_snapshot(df)

    section("완료")
    print(f"상세 리포트 저장 위치: {OUT_DIR}")


if __name__ == "__main__":
    main()
