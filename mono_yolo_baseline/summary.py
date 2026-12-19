"""Collect completed standalone evaluation JSONs into a CSV; no training needed."""

import argparse
import csv
import json
from pathlib import Path

from .common import PACKAGE


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=str(PACKAGE / "evaluation"))
    p.add_argument("--out", default=str(PACKAGE / "baseline_summary.csv"))
    a = p.parse_args()
    records = []
    for path in sorted(Path(a.dir).rglob("baseline_metrics.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        item["result_file"] = str(path)
        item.pop("speed_ms_per_image", None)
        records.append(item)
    if not records:
        raise SystemExit("No baseline_metrics.json found; run val first")
    fields = list(dict.fromkeys(k for row in records for k in row))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    print(f"[SAVED] {out} ({len(records)} runs)")


if __name__ == "__main__":
    main()
