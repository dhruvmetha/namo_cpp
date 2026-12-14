#!/usr/bin/env python3
"""Q3 per level: would knowing the physics before the first push have helped? From flip_check.py results.

Unknown-physics study (card EXP-2026-12-14), one-push problems, first push only. Per problem and level (the truth):
- oracle: some push of the pool opens in the true level (knowing the physics, you pick it);
- best blind: the push that opens in the most OTHER levels of the family, tried in the held-out level (leave one out;
  ties: one that opens in the frozen scene, then pool order), so the blind pick never sees the truth;
- nominal: the share of frozen-scene openers that still open in the level (a nominal opener picked at random).
Q3 reads oracle minus best blind (what advance knowledge buys) and best blind minus nominal (what a physics-aware but
blind pick buys over trusting nominal physics). Same numbers as robust_gap.py, split by level instead of pooled.

Usage:
  python scripts/hidden_physics/q3_levels.py <flip results dir> [...]
"""

import collections
import json
import sys
from pathlib import Path


def main():
    for folder in map(Path, sys.argv[1:]):
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("problem_*.json"))]
        worlds = [w for w in rows[0]["runs"] if w != "frozen"]
        table = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            runs = r["runs"]
            if not all(isinstance(runs.get(w), list) for w in worlds):
                continue
            n = len(runs["frozen"])
            nominal = [i for i in range(n) if runs["frozen"][i]["opened"]]
            for truth in worlds:
                others = [w for w in worlds if w != truth]
                pick = max(range(n), key=lambda i: (sum(runs[w][i]["opened"] for w in others), runs["frozen"][i]["opened"], -i))
                t = table[(r["difficulty"], truth)]
                t["oracle"].append(any(runs[truth][i]["opened"] for i in range(n)))
                t["blind"].append(runs[truth][pick]["opened"])
                t["nominal"].append(sum(runs[truth][i]["opened"] for i in nominal) / len(nominal) if nominal else 0.0)
        print(f"{folder}: share of problems whose first push opens, %: oracle / best blind / nominal; then oracle-blind, blind-nominal")
        for tier in ("easy", "medium", "hard"):
            for truth in worlds:
                t = table[(tier, truth)]
                if t:
                    o, b, m = (100 * sum(t[k]) / len(t[k]) for k in ("oracle", "blind", "nominal"))
                    print(f"  {tier:6s} {truth:6s} n={len(t['oracle']):3d}  {o:5.1f} / {b:5.1f} / {m:5.1f}   {o - b:+5.1f}  {b - m:+5.1f}")


if __name__ == "__main__":
    main()
