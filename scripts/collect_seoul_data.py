"""
서울시 우리마을가게 상권분석서비스 Open API 전체 수집기.

사용법:
    python scripts/collect_seoul_data.py                # 4개 테이블 전부
    python scripts/collect_seoul_data.py --table selng   # 특정 테이블만

일일 호출 한도에 걸리면 자동으로 멈추고, data/checkpoints/*.json 에
마지막으로 받은 위치를 저장한다. 같은 명령을 다시 실행하면 그 지점부터
이어받는다(이미 받은 데이터는 다시 받지 않음).
"""

import argparse
import json
import sys
import time
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import pandas as pd
import requests
from dotenv import load_dotenv
import os

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.environ.get("SEOUL_OPENAPI_KEY")
if not API_KEY:
    sys.exit(".env에 SEOUL_OPENAPI_KEY가 없습니다.")

BASE_URL = "http://openapi.seoul.go.kr:8088"
PAGE_SIZE = 1000
RAW_DIR = ROOT / "data" / "raw"
CKPT_DIR = ROOT / "data" / "checkpoints"
RAW_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# 확인된 5개 테이블 (2026-07-14 기준)
TABLES = {
    "selng": "VwsmTrdarSelngQq",   # 상권-추정매출
    "flpop": "VwsmTrdarFlpopQq",   # 상권-생활인구(유동인구)
    "stor":  "VwsmTrdarStorQq",    # 상권-점포(경쟁·개폐업)
    "fclty": "VwsmTrdarFcltyQq",   # 상권-집객시설
    "relm":  "TbgisTrdarRelm",     # 영역-상권 (자치구/행정동/좌표) — 분기 없는 정적 테이블
}

QUOTA_ERROR_CODES = {"ERROR-336", "ERROR-337", "ERROR-500", "INFO-100"}


def ckpt_path(service: str) -> Path:
    return CKPT_DIR / f"{service}.json"


def load_checkpoint(service: str) -> int:
    p = ckpt_path(service)
    if p.exists():
        return json.loads(p.read_text())["next_start"]
    return 1


def save_checkpoint(service: str, next_start: int) -> None:
    ckpt_path(service).write_text(json.dumps({"next_start": next_start}))


def fetch_page(service: str, start: int, end: int) -> dict:
    url = f"{BASE_URL}/{API_KEY}/json/{service}/{start}/{end}/"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def collect(alias: str, service: str) -> None:
    out_path = RAW_DIR / f"{alias}.csv"
    start = load_checkpoint(service)

    if start == 1 and out_path.exists():
        out_path.unlink()

    print(f"[{alias}] {service} 수집 시작 (start={start})")

    total = None
    while True:
        end = start + PAGE_SIZE - 1
        try:
            payload = fetch_page(service, start, end)
        except requests.RequestException as e:
            print(f"[{alias}] 네트워크 오류: {e} — 나중에 재실행하면 이어받습니다.")
            return

        body = payload.get(service)
        if body is None:
            code = payload.get("RESULT", {}).get("CODE", "UNKNOWN")
            msg = payload.get("RESULT", {}).get("MESSAGE", "")
            print(f"[{alias}] 중단 ({code}): {msg}")
            if code in QUOTA_ERROR_CODES:
                print(f"[{alias}] 일일 한도로 추정됩니다. 내일 같은 명령으로 재실행하면 start={start}부터 이어받습니다.")
            return

        result_code = body["RESULT"]["CODE"]
        if result_code not in ("INFO-000",):
            print(f"[{alias}] 응답 코드 {result_code}: {body['RESULT']['MESSAGE']} — 여기서 중단.")
            return

        rows = body.get("row", [])
        total = body["list_total_count"]
        if not rows:
            print(f"[{alias}] 더 받을 행이 없습니다. 완료.")
            save_checkpoint(service, start)
            break

        df = pd.DataFrame(rows)
        df.to_csv(out_path, mode="a", header=not out_path.exists(), index=False, encoding="utf-8-sig")
        got = len(rows)
        print(f"[{alias}] {start}~{end} 받음 ({got}건) — 누적 {min(end, total)}/{total}")

        next_start = start + got
        save_checkpoint(service, next_start)
        start = next_start

        if start > total:
            print(f"[{alias}] 전체 {total}건 수집 완료 -> {out_path}")
            break

        time.sleep(0.2)  # 과도한 연속 호출 방지


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", choices=list(TABLES.keys()), help="특정 테이블만 수집")
    args = parser.parse_args()

    targets = {args.table: TABLES[args.table]} if args.table else TABLES
    for alias, service in targets.items():
        collect(alias, service)
        print()


if __name__ == "__main__":
    main()
