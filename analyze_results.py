"""Summarize FACADE experiment JSON files."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev


def _count(records, key):
    counts = {}
    for record in records:
        value = str(record.get(key))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def summarize_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    rows = []
    for method, result in data["results"].items():
        row = {
            "file": path.name,
            "method": method,
            "avg_acc": result["average_accuracy"],
            "forgetting": result["forgetting"],
            "trainable": result["trainable_parameters"],
            "shared": result.get("shared_components", 0),
            "private": result.get("private_components", 0),
            "candidates": result.get("candidate_components", 0),
            "promotions": len(result.get("promotion_records", [])),
            "alignments": len(result.get("alignment_records", [])),
        }
        mechanism = result.get("mechanism_summary", {})
        row.update(
            {
                "reused_shared": mechanism.get("num_reused_shared_atoms", 0),
                "usage_max": mechanism.get("shared_usage_max", 0),
                "usage_mean": mechanism.get("shared_usage_mean", 0.0),
                "memory_ratio": mechanism.get(
                    "memory_ratio_vs_independent_inference", math.nan
                ),
            }
        )
        rows.append(row)
    return {"config": data.get("config", {}), "rows": rows}


def print_rows(rows):
    headers = [
        "file",
        "method",
        "avg_acc",
        "forgetting",
        "shared",
        "private",
        "promotions",
        "alignments",
        "reused_shared",
        "usage_max",
        "memory_ratio",
    ]
    print("\t".join(headers))
    for row in rows:
        values = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                value = f"{value:.4f}"
            values.append(str(value))
        print("\t".join(values))


def print_aggregate(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    print("\nAggregate")
    for method, method_rows in grouped.items():
        avg_values = [row["avg_acc"] for row in method_rows]
        forgetting_values = [row["forgetting"] for row in method_rows]
        print(
            f"{method}: avg_acc={mean(avg_values):.4f}+/-{pstdev(avg_values):.4f}, "
            f"forgetting={mean(forgetting_values):.4f}+/-{pstdev(forgetting_values):.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment outputs")
    parser.add_argument("files", nargs="+", help="JSON result files")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    rows = []
    for file_name in args.files:
        rows.extend(summarize_file(Path(file_name))["rows"])
    print_rows(rows)
    if args.aggregate:
        print_aggregate(rows)


if __name__ == "__main__":
    main()

