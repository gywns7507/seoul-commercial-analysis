"""프로젝트 CSV 산출물의 컬럼명을 한글로 보여주기 위한 테이블 정의서 로더.

배경: 대시보드 곳곳에 컬럼명 -> 한글 라벨 매핑이 파일마다 따로따로 하드코딩돼
있으면(예: Top10/Bottom10 탭만 한글화되고 나머지 탭은 그대로인 상태) 새 컬럼이
생길 때마다 표현이 어긋나기 쉽다. 이 모듈은 두 정의 파일을 하나의 진실 공급원으로
삼아, 배치 스크립트와 대시보드가 전부 여기서만 라벨을 가져오게 한다.

정의 파일
--------
  data/data_dictionary.csv        — 컬럼 코드 -> 한글 라벨 / 카테고리 / 설명
  data/data_dictionary_values.csv — 특정 컬럼의 코드값 -> 한글 라벨
                                     (예: TRDAR_CLUSTER의 0/1/2)

새 컬럼이 생기면 data_dictionary.csv에 한 줄만 추가하면 대시보드 전체에 반영된다
(정의서에 없는 컬럼은 원래 코드 그대로 보여준다 — 조용히 다른 이름으로 바뀌는 것보다
"아직 라벨이 없다"는 게 눈에 띄는 편이 안전).
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DICT_PATH = ROOT / "data" / "data_dictionary.csv"
VALUES_PATH = ROOT / "data" / "data_dictionary_values.csv"

def load_dictionary() -> pd.DataFrame:
    return pd.read_csv(DICT_PATH, encoding="utf-8-sig")


def load_value_dictionary() -> pd.DataFrame:
    return pd.read_csv(VALUES_PATH, encoding="utf-8-sig")


def _label_lookup() -> dict:
    # 매 호출마다 CSV를 새로 읽는다(수십 행짜리 파일이라 비용은 무시할 수준) —
    # 프로세스 수명 동안 값을 들고 있는 캐시를 두면, Streamlit이 스크립트를
    # 재실행해도 이미 import된 모듈의 전역변수는 안 비워져서 CSV를 고쳐도
    # 실행 중인 앱에는 반영이 안 되는 문제가 생긴다.
    d = load_dictionary()
    return dict(zip(d["column"], d["label_kr"]))


def _value_lookup() -> dict:
    v = load_value_dictionary()
    return {
        col: dict(zip(sub["raw_value"].astype(str), sub["label_kr"]))
        for col, sub in v.groupby("column")
    }


def flabel(code: str) -> str:
    """컬럼 코드 -> 한글 라벨. 정의서에 없으면 원래 코드를 그대로 돌려준다."""
    return _label_lookup().get(code, code)


def rename_kr(df: pd.DataFrame) -> pd.DataFrame:
    """데이터프레임의 모든 컬럼명을 정의서 기준 한글 라벨로 바꾼다."""
    return df.rename(columns={c: flabel(c) for c in df.columns})


def with_friendly_values(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """column의 코드값(예: TRDAR_CLUSTER의 0/1/2)을 정의서 기준 한글 이름으로 치환."""
    value_map = _value_lookup()
    if column not in df.columns or column not in value_map:
        return df
    df = df.copy()
    mapping = value_map[column]
    df[column] = df[column].astype(str).map(mapping).fillna(df[column].astype(str))
    return df
