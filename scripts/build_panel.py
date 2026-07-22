"""
수집된 4개 원본 테이블을 상권x업종x분기 단위 분석 패널로 조인한다.

- selng(매출), stor(점포)  : 상권 x 업종 x 분기 단위 -> 그대로 조인
- flpop(생활인구), fclty(집객시설) : 상권 x 분기 단위 (업종 차원 없음)
  -> 같은 상권x분기에 속한 모든 업종 행에 동일한 값을 붙인다(broadcast join).
- relm(영역-상권, 자치구/행정동/좌표) : 상권 단위의 정적 테이블(분기 없음, 현재 시점 스냅샷)
  -> 상권코드(TRDAR_CD) 하나로만 조인. 스냅샷 시점 이후 없어졌거나 이름이 바뀐 옛 상권코드는
     자치구 정보가 비어있을 수 있다(조인 성공률로 확인).

기준(base)은 selng. 매출이 없는 상권x업종x분기는애초에 분석 대상이 아니므로
나머지 테이블은 전부 left join.
"""

import sys
from pathlib import Path

import pandas as pd

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data"

KEY3 = ["TRDAR_CD", "STDR_YYQU_CD", "SVC_INDUTY_CD"]  # 상권 x 분기 x 업종
KEY2 = ["TRDAR_CD", "STDR_YYQU_CD"]                   # 상권 x 분기

# 조인 키는 전부 문자열로 고정 (앞자리 0 소실/타입 불일치 방지)
KEY_DTYPES = {"TRDAR_CD": str, "STDR_YYQU_CD": str, "SVC_INDUTY_CD": str}


def read(name: str) -> pd.DataFrame:
    path = RAW_DIR / f"{name}.csv"
    df = pd.read_csv(path, dtype=KEY_DTYPES, encoding="utf-8-sig", low_memory=False)
    print(f"[read] {name}: {len(df):,}행, {len(df.columns)}컬럼")
    return df


def main():
    selng = read("selng")
    stor = read("stor")
    flpop = read("flpop")
    fclty = read("fclty")
    relm = read("relm")

    # 점포 테이블은 상권x업종x분기 기준 유니크해야 함 (아니면 조인 시 행 폭발)
    dup = stor.duplicated(subset=KEY3).sum()
    if dup:
        print(f"[경고] stor에 키 중복 {dup}건 -> 첫 행만 사용")
        stor = stor.drop_duplicates(subset=KEY3, keep="first")

    for name, df in [("flpop", flpop), ("fclty", fclty)]:
        dup = df.duplicated(subset=KEY2).sum()
        if dup:
            print(f"[경고] {name}에 키 중복 {dup}건 -> 첫 행만 사용")
            df.drop_duplicates(subset=KEY2, keep="first", inplace=True)

    dup = relm.duplicated(subset=["TRDAR_CD"]).sum()
    if dup:
        print(f"[경고] relm에 키 중복 {dup}건 -> 첫 행만 사용")
        relm = relm.drop_duplicates(subset=["TRDAR_CD"], keep="first")

    panel = selng.merge(
        stor.drop(columns=["TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD_NM", "SVC_INDUTY_CD_NM"], errors="ignore"),
        on=KEY3, how="left", suffixes=("", "_stor"),
    )
    panel = panel.merge(
        flpop.drop(columns=["TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD_NM"], errors="ignore"),
        on=KEY2, how="left", suffixes=("", "_flpop"),
    )
    panel = panel.merge(
        fclty.drop(columns=["TRDAR_SE_CD", "TRDAR_SE_CD_NM", "TRDAR_CD_NM"], errors="ignore"),
        on=KEY2, how="left", suffixes=("", "_fclty"),
    )
    panel = panel.merge(
        relm[["TRDAR_CD", "SIGNGU_CD", "SIGNGU_CD_NM", "ADSTRD_CD", "ADSTRD_CD_NM",
              "XCNTS_VALUE", "YDNTS_VALUE", "RELM_AR"]],
        on="TRDAR_CD", how="left",
    )

    # 가독성: 자치구/행정동을 상권명 바로 옆으로 이동 (CSV로 훑어볼 때 위치가 한눈에 보이도록)
    loc_cols = ["SIGNGU_CD_NM", "ADSTRD_CD_NM"]
    front = ["TRDAR_CD", "TRDAR_CD_NM", "TRDAR_SE_CD_NM"] + loc_cols
    remaining = [c for c in panel.columns if c not in front]
    panel = panel[front + remaining]

    print(f"\n[panel] 최종 {len(panel):,}행, {len(panel.columns)}컬럼 (base selng={len(selng):,}행)")
    assert len(panel) == len(selng), "조인 중 행 수가 변했습니다 — 중복 키를 확인하세요."

    # 조인 성공률(coverage) — 각 원본 테이블 값이 실제로 얼마나 채워졌는지
    coverage = {
        "stor(점포)": panel["STOR_CO"].notna().mean() if "STOR_CO" in panel else None,
        "flpop(생활인구)": panel["TOT_FLPOP_CO"].notna().mean() if "TOT_FLPOP_CO" in panel else None,
        "fclty(집객시설)": panel["VIATR_FCLTY_CO"].notna().mean() if "VIATR_FCLTY_CO" in panel else None,
        "relm(자치구/행정동)": panel["SIGNGU_CD_NM"].notna().mean() if "SIGNGU_CD_NM" in panel else None,
    }
    print("\n[조인 성공률]")
    for k, v in coverage.items():
        print(f"  {k}: {v:.1%}" if v is not None else f"  {k}: 컬럼 없음")

    out_path = OUT_DIR / "panel.parquet"
    panel.to_parquet(out_path, index=False)
    print(f"\n저장 완료 -> {out_path} ({out_path.stat().st_size / 1e6:.1f}MB)")

    csv_path = OUT_DIR / "panel_sample.csv"
    panel.head(200).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"미리보기(200행) -> {csv_path}")


if __name__ == "__main__":
    main()
