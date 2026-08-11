"""Analyze a FACADE 2D threshold-matrix summary.csv.

Reports, for one dataset:
  [1] best ACC config(s)
  [2] best (lowest) memory_ratio config(s)
  [3] Pareto frontier (non-dominated wrt acc up, mem down)
  [4] knee point (closest to utopia on the Pareto front)
  [5] per-tolerance most-compressed configs
  [*] default 0.7/0.7 reference

Usage:
  python analyze_threshold_matrix.py --summary <path.csv> [--name "Label"]
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Row:
    sh: float
    cand: float
    acc: float      # percent
    mem: float      # memory ratio (<=1)
    comp: int


def load(path: Path) -> list[Row]:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    out = []
    for r in rows:
        out.append(Row(
            sh=float(r["tau_sh"]),
            cand=float(r["tau_cand"]),
            acc=float(r["avg_acc"]) * 100,
            mem=float(r["memory_ratio"]),
            comp=int(float(r["inference_components"])),
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    data = load(args.summary)
    name = args.name or args.summary.parent.name
    accs = [d.acc for d in data]
    mems = [d.mem for d in data]
    amax, amin = max(accs), min(accs)
    mmax, mmin = max(mems), min(mems)
    ar = amax - amin or 1.0
    mr = mmax - mmin or 1.0

    print("=" * 72)
    print(f"{name}  ({len(data)} configs)")
    print("=" * 72)
    print(f"acc range : {amin:.2f} ~ {amax:.2f}   mem range: {mmin:.3f} ~ {mmax:.3f}")
    print(f"utopia    : acc={amax:.2f}%  mem={mmin:.3f}")

    # [1] best acc
    best_acc = max(data, key=lambda d: (d.acc, -d.mem))
    ties = [d for d in data if abs(d.acc - best_acc.acc) < 1e-9]
    print(f"\n[1] ACC highest: {best_acc.acc:.2f}%   ({len(ties)} tied)")
    for d in sorted(ties, key=lambda x: x.mem)[:6]:
        print(f"    sh={d.sh:.1f} cand={d.cand:.1f}  acc={d.acc:.2f}  mem={d.mem:.3f}  comp={d.comp}")

    # [2] best mem
    best_mem = min(data, key=lambda d: (d.mem, -d.acc))
    mties = [d for d in data if abs(d.mem - best_mem.mem) < 1e-9]
    print(f"\n[2] MEM lowest: {best_mem.mem:.3f} (save {(1-best_mem.mem)*100:.1f}%)   ({len(mties)} tied)")
    for d in sorted(mties, key=lambda x: -x.acc)[:6]:
        print(f"    sh={d.sh:.1f} cand={d.cand:.1f}  acc={d.acc:.2f}  mem={d.mem:.3f}  comp={d.comp}")

    # [3] Pareto frontier
    pareto = [d for d in data if not any(
        o.acc >= d.acc and o.mem <= d.mem and (o.acc > d.acc or o.mem < d.mem)
        for o in data)]
    seen = set()
    P = []
    for d in sorted(pareto, key=lambda x: x.mem):
        k = (round(d.acc, 4), round(d.mem, 6))
        if k not in seen:
            seen.add(k)
            P.append(d)
    print(f"\n[3] Pareto frontier ({len(P)} non-dominated points):")
    for d in P:
        print(f"    sh={d.sh:.1f} cand={d.cand:.1f}  acc={d.acc:.2f}  mem={d.mem:.3f}  comp={d.comp}")

    # [4] knee = closest to utopia on Pareto front (normalized)
    best = min(P, key=lambda d: math.hypot((amax - d.acc) / ar, (d.mem - mmin) / mr))
    print(f"\n[4] KNEE (closest to utopia on Pareto):")
    for d in P:
        dn = math.hypot((amax - d.acc) / ar, (d.mem - mmin) / mr)
        mark = " <<<" if d is best else ""
        print(f"    sh={d.sh:.1f} cand={d.cand:.1f}  acc={d.acc:.2f}  mem={d.mem:.3f}  dist={dn:.3f}{mark}")

    # [5] per-tolerance most-compressed
    print(f"\n[5] Most-compressed configs under ACC tolerance:")
    for tol in (0.5, 1.0, 1.5, 2.0, 3.0):
        cands = [d for d in data if d.acc >= amax - tol]
        b = min(cands, key=lambda x: (x.mem, -x.acc))
        print(f"   tol -{tol:.1f}pp: sh={b.sh:.1f} cand={b.cand:.1f}  acc={b.acc:.2f}(-{amax-b.acc:.2f})  "
              f"mem={b.mem:.3f}  save {(1-b.mem)*100:.1f}%  comp={b.comp}")

    # [*] default
    d07 = next(d for d in data if abs(d.sh - 0.7) < 1e-9 and abs(d.cand - 0.7) < 1e-9)
    dom = [o for o in data if o.acc >= d07.acc and o.mem <= d07.mem and (o.acc > d07.acc or o.mem < d07.mem)]
    st = "Pareto-optimal" if not dom else f"DOMINATED by {len(dom)} pts"
    print(f"\n[*] default 0.7/0.7: acc={d07.acc:.2f}  mem={d07.mem:.3f}  comp={d07.comp}  [{st}]")
    if dom:
        b = min(dom, key=lambda x: x.mem)
        print(f"      better: sh={b.sh:.1f} cand={b.cand:.1f}  acc={b.acc:.2f}  mem={b.mem:.3f}")


if __name__ == "__main__":
    main()
