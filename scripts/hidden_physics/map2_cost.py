#!/usr/bin/env python3
"""Simulator cost of map_2push.py per (problem, world), to size two-push samples of new physics families.

Sums the calls and seconds of every chunk of a (problem, world) that has all its chunks, and reports by tier and
world family: median, mean, 90th percentile and maximum calls, and core-seconds. A call is one executed push
(first push or finish). Seconds are the box the chunk ran on; compare them only within one box.

Usage: python scripts/hidden_physics/map2_cost.py <map2push dir> <input/one_keyhole> [--json out.json]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", type=Path)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    tier = {r["index"]: r["difficulty"] for r in map(json.loads, (args.problems / "manifest.jsonl").read_text().splitlines())}
    chunks = defaultdict(list)
    for path in args.maps.glob("*/problem_*/roots_*.json"):
        text = path.read_text()
        if text.strip():
            r = json.loads(text)
            chunks[(r["world"], r["index"])].append((r["last"] - r["first"], r["roots_total"], r["calls"], r["seconds"]))
    cost = defaultdict(list)  # (family, tier) -> [(calls, seconds)]
    for (world, index), parts in chunks.items():
        if sum(p[0] for p in parts) != parts[0][1]:
            continue
        family = re.sub(r"\d+$", "", world)
        cost[(family, tier[index])].append((sum(p[2] for p in parts), sum(p[3] for p in parts)))
    out = {}
    print(f"{'family':10s} {'tier':7s} {'n':>5s} {'calls median':>12s} {'mean':>7s} {'p90':>7s} {'max':>7s} {'core-s median':>13s} {'mean':>7s} {'s/call':>7s}")
    for family in sorted({f for f, _ in cost}):
        for t in TIERS:
            items = sorted(cost.get((family, t), []))
            if not items:
                continue
            calls = sorted(c for c, _ in items)
            secs = sorted(s for _, s in items)
            n = len(items)
            s = dict(n=n, calls_median=calls[n // 2], calls_mean=sum(calls) / n, calls_p90=calls[int(0.9 * n)],
                     calls_max=calls[-1], seconds_median=secs[n // 2], seconds_mean=sum(secs) / n,
                     seconds_per_call=sum(secs) / sum(calls))
            out[f"{family}/{t}"] = s
            print(f"{family:10s} {t:7s} {n:5d} {s['calls_median']:12d} {s['calls_mean']:7.0f} {s['calls_p90']:7d} {s['calls_max']:7d} "
                  f"{s['seconds_median']:13.0f} {s['seconds_mean']:7.0f} {s['seconds_per_call']:7.3f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
