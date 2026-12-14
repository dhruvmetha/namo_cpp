#!/usr/bin/env python3
"""How often one push identifies the door object's level, from flip_check.py results (every first push in every world).

Unknown-physics study (card EXP-2026-12-14). A family's worlds are the candidate levels (for example dm010-dm500).
For each problem and each level taken as the truth, after one push the consistent candidates are the levels whose
outcome of that push (pushed block and car pose) matches the truth's within 1 mm and 0.5 degrees. Two first pushes:
- robust: the push that opens in the most levels (ties: one that opens in the frozen scene, then pool order), the
  first push of identify_plan.py;
- every nominal opener (a push that opens in the frozen scene).
Pinned = only the truth is left.

Usage:
  python scripts/hidden_physics/pin_down.py <flip results dir> [<flip results dir> ...]
"""

import collections
import json
import math
import sys
from pathlib import Path

TOL_MM, TOL_DEG = 1.0, 0.5


def close(p, q):
    turn = abs(math.degrees(math.atan2(math.sin(p[2] - q[2]), math.cos(p[2] - q[2]))))
    return 1000 * math.hypot(p[0] - q[0], p[1] - q[1]) <= TOL_MM and turn <= TOL_DEG


def consistent(runs, worlds, truth, i):
    return sum(close(runs[c][i]["pose"], runs[truth][i]["pose"]) and close(runs[c][i]["robot"], runs[truth][i]["robot"])
               for c in worlds)


def main():
    for folder in map(Path, sys.argv[1:]):
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("problem_*.json"))]
        worlds = [w for w in rows[0]["runs"] if w != "frozen"]
        robust = collections.defaultdict(collections.Counter)
        nominal = collections.defaultdict(collections.Counter)
        for r in rows:
            runs = r["runs"]
            if not all(isinstance(runs.get(w), list) for w in worlds):
                continue
            n = len(runs["frozen"])
            first = max(range(n), key=lambda i: (sum(runs[w][i]["opened"] for w in worlds), runs["frozen"][i]["opened"], -i))
            for truth in worlds:
                robust[(r["difficulty"], truth)][consistent(runs, worlds, truth, first)] += 1
                for i in range(n):
                    if runs["frozen"][i]["opened"]:
                        nominal[(r["difficulty"], truth)][consistent(runs, worlds, truth, i)] += 1
        print(f"{folder}: {len(rows)} problems, candidate levels {' '.join(worlds)}")
        print("  tier   truth   | robust first push: pinned share, then {candidates left: problems} | nominal openers: pinned share")
        for tier in ("easy", "medium", "hard"):
            for truth in worlds:
                a, b = robust[(tier, truth)], nominal[(tier, truth)]
                if a:
                    print(f"  {tier:6s} {truth:7s} | {100 * a[1] / sum(a.values()):5.1f}%  {dict(sorted(a.items()))}"
                          f" | {100 * b[1] / max(1, sum(b.values())):5.1f}% of {sum(b.values())}")


if __name__ == "__main__":
    main()
