"""严格校验 v7 最终提交 CSV 是否符合课程平台格式。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_test_ids(path: Path) -> list[int]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["user_id", "symptom_ids"]:
            raise ValueError("test.csv 表头错误")
        return [int(row["user_id"]) for row in reader]


def verify(submission: Path, test_csv: Path, n_items: int = 805) -> None:
    expected_ids = read_test_ids(test_csv)
    expected = set(expected_ids)
    with submission.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["user_id", "item_ids"]:
            raise ValueError(f"提交表头应为 user_id,item_ids，实际为 {header}")
        seen: set[int] = set()
        rows = 0
        for line_no, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"第 {line_no} 行列数错误")
            uid = int(row[0])
            items = json.loads(row[1])
            if uid in seen:
                raise ValueError(f"user_id 重复：{uid}")
            if uid not in expected:
                raise ValueError(f"存在额外 user_id：{uid}")
            if (not isinstance(items, list) or len(items) != 5 or len(set(items)) != 5
                    or any(type(i) is not int or not 0 <= i < n_items for i in items)):
                raise ValueError(f"第 {line_no} 行不是 5 个互异合法 item_id")
            seen.add(uid)
            rows += 1
    if seen != expected:
        missing = sorted(expected - seen)[:10]
        raise ValueError(f"缺少 user_id：{missing}")
    print(f"校验通过：{rows} 条测试记录，表头、覆盖范围、5 个互异合法药材 ID 均正确。")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", type=Path,
                    default=root / "outputs" / "submission_v7_routed_pmi02.csv")
    ap.add_argument("--test-csv", type=Path, default=root / "data" / "test.csv")
    ap.add_argument("--n-items", type=int, default=805)
    args = ap.parse_args()
    verify(args.submission, args.test_csv, args.n_items)


if __name__ == "__main__":
    main()
