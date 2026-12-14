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
Families of draws (Nov 30: mix, comr, mass, masscom; set v2: wm, wc, ww, wb) get all four; ordered levels (Nov 30:
bm, bc; set v2: dm, df, dc, dw, db) get each level on its own, without the leave-one-out column. Only problems with
every chunk of the frozen rerun and every world count.

With --lost (flip_post.py's {world: [index, ...]} of one-push problems with no opener left, several files allowed) and
--lost-maps (map_2push.py run on those problems), also reports per world and tier how many of them the two-push
oracle still solves (some first push is a valid setup there), over the ones whose map is complete.

--extra-maps adds map directories for problems that ran on another machine (problems 373, 463, 504 refuse the
certified start on Amarel).

Usage: python scripts/hidden_physics/robust_gap_2push.py <map2push dir> <input/one_keyhole> [--extra-maps dir ...]
    [--lost lost.json ... --lost-maps dir ...] [--json out.json]
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from report_map2 import good, load, mean

TIERS = ("easy", "medium", "hard")
DRAWS = ("mix", "comr", "mass", "masscom", "wm", "wc", "ww", "wb")
LEVELS = ("bm", "bc", "dm", "df", "dc", "dw", "db")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", type=Path)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--families", nargs="*", help="only these families (default: every family present)")
    parser.add_argument("--extra-maps", type=Path, nargs="*", default=[])
    parser.add_argument("--lost", type=Path, nargs="*", default=[])
    parser.add_argument("--lost-maps", type=Path, nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows = {r["index"]: r for r in map(json.loads, (args.problems / "manifest.jsonl").read_text().splitlines())}
    worlds = None
    if args.families:
        names = {p.name for root in [args.maps, *args.extra_maps] for p in root.iterdir()}
        worlds = sorted(w for w in names if w == "frozen" or re.sub(r"\d+$", "", w) in args.families)
    data = load(args.maps, worlds, args.workers)
    for extra in args.extra_maps:
        data.update(load(extra, worlds, args.workers))
    families = defaultdict(list)
    for w in sorted({w for w, _ in data} - {"frozen"}):
        families[re.sub(r"\d+$", "", w)].append(w)
    out = {}
    for tier in TIERS:
        idx = sorted(i for i, r in rows.items() if r["horizon"] == 2 and r["difficulty"] == tier)
        print(f"\n2-push {tier}: {len(idx)} problems in the tier")
        print(f"  {'family':8s} {'n':>4s} {'worlds':>6s} {'oracle':>7s} {'robust':>7s} {'nominal':>8s} {'random':>7s} {'one-push':>9s}  frozen good / problem")
        for family in [f for f in DRAWS + LEVELS if f in families and (not args.families or f in args.families)]:
            ws = families[family]
            ready = [i for i in idx if all((w, i) in data for w in ws + ["frozen"])]
            if family in DRAWS:
                worlds = [ws]
            else:
                worlds = [[w] for w in ws]
            if not ready:
                print(f"  {family:8s} no problem has a complete map in every world and the frozen rerun")
                continue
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
    if args.lost:
        lost = {}
        for path in args.lost:
            lost.update(json.loads(path.read_text()))
        maps1 = {}
        for root in args.lost_maps:
            maps1.update(load(root, workers=args.workers))
        print("\none-push problems with no one-push opener left: solved within two pushes in that world?")
        print(f"  {'world':7s} " + " ".join(f"{t + ' lost/complete/2push':>26s}" for t in TIERS))
        for w in sorted(lost):
            cells = []
            for tier in TIERS:
                idx = [i for i in lost[w] if rows[i]["difficulty"] == tier]
                done = [i for i in idx if (w, i) in maps1]
                solved = sum(any(good(x) for x in maps1[(w, i)].values()) for i in done)
                out[f"lost/{w}/{tier}"] = dict(lost=len(idx), complete=len(done), two_push=solved)
                cells.append(f"{len(idx):>10d}/{len(done):>3d}/{solved:>3d}")
            print(f"  {w:7s} " + " ".join(f"{c:>26s}" for c in cells))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
