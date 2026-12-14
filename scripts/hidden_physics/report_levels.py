#!/usr/bin/env python3
"""One-push useful set across ordered physics levels (the door-object sweeps bm005-bm050 and bc00-bc60).

The levels are a dose, not draws from one distribution, so this reports each level on its own, by tier:
- problems with any opener (some first push opens the passage at that level);
- nominal openers that still open: per problem, the share of the frozen rerun's openers that open at the level,
  averaged over problems with at least one; and the pooled share over all of them;
- new openers: pushes that open at the level and not in the frozen rerun, per problem;
- the pushed block's travel: distance from its start (start_poses.py) to where the push left it. Median travel at
  the level, the median ratio to the same push's travel in the frozen rerun over pushes that moved it at least
  5 mm there, and the share of those pushes that moved it less than half as far (stalls).

Usage: python scripts/hidden_physics/report_levels.py <merged flip dir>/results <start_poses.json> \
    --levels bm005 bm010 bm020 bm030 bm050 [--json out.json]
"""

import argparse
import json
import math
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("starts", type=Path)
    parser.add_argument("--levels", nargs="+", required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    starts = json.loads(args.starts.read_text())
    problems = [json.loads(p.read_text()) for p in sorted(args.results.glob("problem_*.json"))]
    out = {}
    for tier in TIERS:
        group = [p for p in problems if p["difficulty"] == tier]
        print(f"\n{tier}: {len(group)} problems")
        print(f"  {'world':8s} {'any opener':>10s} {'nominal still open':>19s} {'pooled':>7s} {'new/problem':>11s} "
              f"{'travel mm':>9s} {'vs nominal':>10s} {'stalls':>7s}")
        for world in ["frozen"] + args.levels:
            any_open, still, kept, total, new, travel, ratio = [], [], 0, 0, [], [], []
            for p in group:
                frozen, runs = p["runs"]["frozen"], p["runs"][world]
                start = starts[str(p["index"])]
                any_open.append(any(r["opened"] for r in runs))
                nominal = [i for i, r in enumerate(frozen) if r["opened"]]
                if nominal:
                    still.append(mean(runs[i]["opened"] for i in nominal))
                kept += sum(runs[i]["opened"] for i in nominal)
                total += len(nominal)
                new.append(sum(r["opened"] and not f["opened"] for r, f in zip(runs, frozen)))
                for r, f in zip(runs, frozen):
                    x0, y0, _ = start[r["action"][0]]
                    here = math.hypot(r["pose"][0] - x0, r["pose"][1] - y0)
                    there = math.hypot(f["pose"][0] - x0, f["pose"][1] - y0)
                    travel.append(1000 * here)
                    if there >= 0.005:
                        ratio.append(here / there)
            s = dict(any_opener=mean(any_open), nominal_still_open=mean(still), pooled=kept / max(1, total),
                     new_per_problem=mean(new), travel_mm_median=median(travel), travel_ratio_median=median(ratio),
                     stalls=mean(x < 0.5 for x in ratio), n=len(group))
            out[f"{tier}/{world}"] = s
            print(f"  {world:8s} {100 * s['any_opener']:10.1f} {100 * s['nominal_still_open']:19.1f} {100 * s['pooled']:7.1f} "
                  f"{s['new_per_problem']:11.2f} {s['travel_mm_median']:9.1f} {s['travel_ratio_median']:10.2f} {100 * s['stalls']:6.1f}%")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
