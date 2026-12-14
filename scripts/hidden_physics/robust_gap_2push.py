#!/usr/bin/env python3
"""robust_gap.py for the two-push problems, from map_2push.py outcomes: is a first push good in a world?

A first push is good in a world if it opens the passage itself or is a valid setup there (it completes and some
finish from where it left the blocks opens), so a good first push means the problem is solved within two pushes.
Per tier and world family, first-push good rate in a held-out world:
- oracle: some first push is good there (= the problem is still solvable within two pushes);
- robust (leave-one-out): the single first push good in the most OTHER worlds of the family, ties by frozen;
- nominal: a first push drawn uniformly from those good in the frozen rerun, averaged;
- random: a first push drawn uniformly from the pool;
plus the share of worlds where some first push opens directly (the problem became one-push there).
Families of draws (mix, comr, mass, masscom) get all four; ordered levels (bm, bc) get each level on its own,
without the leave-one-out column. Only problems with every chunk of the frozen rerun and every world count.

Usage: python scripts/hidden_physics/robust_gap_2push.py <map2push dir> <input/one_keyhole> [--json out.json]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from report_map2 import good, load, mean

TIERS = ("easy", "medium", "hard")
DRAWS = ("mix", "comr", "mass", "masscom")
LEVELS = ("bm", "bc")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", type=Path)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows = {r["index"]: r for r in map(json.loads, (args.problems / "manifest.jsonl").read_text().splitlines())}
    data = load(args.maps)
    families = defaultdict(list)
    for w in sorted({w for w, _ in data} - {"frozen"}):
        families[re.sub(r"\d+$", "", w)].append(w)
    out = {}
    for tier in TIERS:
        idx = sorted(i for i, r in rows.items() if r["horizon"] == 2 and r["difficulty"] == tier)
        print(f"\n2-push {tier}: {len(idx)} problems in the tier")
        print(f"  {'family':8s} {'n':>4s} {'worlds':>6s} {'oracle':>7s} {'robust':>7s} {'nominal':>8s} {'random':>7s} {'one-push':>9s}  frozen good / problem")
        for family in [f for f in DRAWS + LEVELS if f in families]:
            ws = families[family]
            ready = [i for i in idx if all((w, i) in data for w in ws + ["frozen"])]
            if family in DRAWS:
                worlds = [ws]
            else:
                worlds = [[w] for w in ws]
            for group in worlds:
                t = defaultdict(list)
                for i in ready:
                    frozen = data[("frozen", i)]
                    acts = sorted(frozen)
                    G = {w: {a: good(data[(w, i)][a]) for a in acts} for w in group}
                    nominal = [a for a in acts if good(frozen[a])]
                    t["frozen_good"].append(len(nominal))
                    for w in group:
                        t["oracle"].append(any(G[w].values()))
                        t["random"].append(mean(G[w].values()))
                        t["nominal"].append(mean(G[w][a] for a in nominal) if nominal else 0.0)
                        t["one_push"].append(any(x["opened"] for x in data[(w, i)].values()))
                        if len(group) > 1:
                            others = [v for v in group if v != w]
                            best = max(acts, key=lambda a: (sum(G[v][a] for v in others), good(frozen[a])))
                            t["robust"].append(G[w][best])
                name = family if len(group) > 1 else group[0]
                s = {k: mean(v) for k, v in t.items()}
                s.update(n=len(ready), worlds=len(group))
                out[f"{tier}/{name}"] = s
                robust = f"{100 * s['robust']:7.1f}" if "robust" in s else f"{'-':>7s}"
                print(f"  {name:8s} {len(ready):4d} {len(group):6d} {100 * s['oracle']:7.1f} {robust} {100 * s['nominal']:8.1f} "
                      f"{100 * s['random']:7.1f} {100 * s['one_push']:9.1f}  {s['frozen_good']:.1f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
