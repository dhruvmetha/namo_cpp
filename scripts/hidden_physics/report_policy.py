#!/usr/bin/env python3
"""SPAR-Policy and Random-Policy closed loop (ppn, up to 10 executed pushes) in the frozen world and hidden-physics worlds.

Reads run_one_keyhole_frozen.py rows under <results>/<world>/<arm>/problem_NNNN.jsonl. Several results roots may be
given (problems that refuse the certified start on one box ran on another); a (world, arm, index) found twice is an
error. In the ppn loop every executed push is one call, so total_calls is the number of pushes executed.

For each world group (--group NAME:w1,w2,...; default frozen plus every other world pooled as "mixed"), by horizon and
tier, per arm family (SPAR = mean of its nfle seeds, Random = mean of its random seeds, the seed range in brackets):
- solved within k executed pushes, k = 1..10 (k = 10 is success within the budget);
- mean pushes, unsolved runs counted at 10;
- median pushes over solved runs.
Only problems every arm finished in every world of the group count (paired). With --manifest (a make_variants.py
manifest with `door_immovable`), problem-worlds whose door object drew the immovable mass are left out of those tables
and reported on their own: runs, share solved, mean pushes spent before the run ended, and the share that stopped
before the budget without solving (the arm gave up early).

Usage: python scripts/hidden_physics/report_policy.py <results> [<results> ...] [--group dm020:dm020 ...]
    [--manifest <variants>/manifest.jsonl] [--json out.json]
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

KS = tuple(range(1, 11))
BUDGET = 10
TIERS = ("easy", "medium", "hard")


def family(arm):
    """SPAR (nfle_*), Random (random_*), or the arm's name without its _s<seed> suffix (spar_search_nominal_s2 pools
    as spar_search_nominal)."""
    return "SPAR" if arm.startswith("nfle") else "Random" if arm.startswith("random") else re.sub(r"_s\d+$", "", arm)


def summarize(runs):
    """runs: list of (solved, calls). Returns solved-within-k list, mean pushes (unsolved = budget), median solved."""
    n = len(runs)
    within = [100 * sum(s and c <= k for s, c in runs) / n for k in KS]
    mean = sum(c if s else BUDGET for s, c in runs) / n
    solved = [c for s, c in runs if s]
    return within, mean, (statistics.median(solved) if solved else float("nan"))


def read(path):
    r = json.loads(path.read_text().splitlines()[0])
    return (path.parent.parent.name, path.parent.name, r["index"],
            dict(solved=r["solved"], calls=r["total_calls"], horizon=r["horizon"], difficulty=r["difficulty"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--group", action="append", default=[], help="NAME:world1,world2,...")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    wanted = {w for g in args.group for w in g.split(":")[1].split(",")}
    paths = [p for root in args.results for d in sorted(root.iterdir()) if d.is_dir() and (not wanted or d.name in wanted)
             for p in d.glob("*/problem_*.jsonl")]
    rows = defaultdict(dict)  # (world, arm) -> index -> row
    with Pool(args.workers) as pool:
        for world, arm, index, row in pool.imap_unordered(read, paths, chunksize=64):
            if index in rows[(world, arm)]:
                raise ValueError(f"{world}/{arm}/{index} found twice")
            rows[(world, arm)][index] = row
    immovable = set()
    if args.manifest:
        for line in args.manifest.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("door_immovable"):
                immovable.add((entry["variant"], entry["index"]))
    worlds = sorted({w for w, _ in rows}, key=lambda w: (w != "frozen", w))
    arms = sorted({a for _, a in rows})
    groups = [(g.split(":")[0], g.split(":")[1].split(",")) for g in args.group] or \
        [("frozen", ["frozen"])] + ([("mixed", [w for w in worlds if w != "frozen"])] if len(worlds) > 1 else [])
    meta = {}
    for table in rows.values():
        for i, r in table.items():
            meta[i] = (r["horizon"], r["difficulty"])
    print(f"arms {arms}; {len(meta)} problems seen")
    out = {}
    for name, ws in groups:
        missing = [(w, a) for w in ws for a in arms if (w, a) not in rows]
        if missing:
            print(f"\n== {name}: skipped, no rows for {missing[:4]}")
            continue
        common = set.intersection(*(set(rows[(w, a)]) for w in ws for a in arms))
        print(f"\n== {name} ({','.join(ws)}): {len(common)} problems finished by every arm in every world")
        for horizon in (1, 2):
            for tier in TIERS:
                idx = sorted(i for i in common if meta[i] == (horizon, tier))
                pairs = [(w, i) for w in ws for i in idx if (w, i) not in immovable]
                if not pairs:
                    continue
                print(f"  {horizon}-push {tier}: {len(pairs)} problem-worlds"
                      f"{f' ({len(ws) * len(idx) - len(pairs)} immovable-door left out)' if len(pairs) < len(ws) * len(idx) else ''}")
                print(f"    {'arm':8s} " + " ".join(f"{'@' + str(k):>5s}" for k in KS) + f" {'mean':>6s} {'med':>4s}  seeds@10")
                for fam in sorted({family(a) for a in arms}, key=lambda f: (f != "SPAR", f)):
                    seeds = [a for a in arms if family(a) == fam]
                    per = [summarize([(rows[(w, a)][i]["solved"], rows[(w, a)][i]["calls"]) for w, i in pairs])
                           for a in seeds]
                    within = [sum(p[0][j] for p in per) / len(per) for j in range(len(KS))]
                    mean = sum(p[1] for p in per) / len(per)
                    med = statistics.median([p[2] for p in per])
                    lo, hi = min(p[0][-1] for p in per), max(p[0][-1] for p in per)
                    print(f"    {fam:8s} " + " ".join(f"{v:5.1f}" for v in within) + f" {mean:6.2f} {med:4.1f}  [{lo:.1f}-{hi:.1f}]")
                    out[f"{name}/{horizon}push/{tier}/{fam}"] = dict(within={f"@{k}": v for k, v in zip(KS, within)},
                        mean_pushes=mean, median_solved=med, seeds=seeds, seed_range_at10=[lo, hi], n=len(pairs))
        imm = [(w, i) for w in ws for i in common if (w, i) in immovable]
        if imm:
            print(f"  immovable door: {len(imm)} problem-worlds")
            for a in arms:
                rs = [rows[(w, a)][i] for w, i in imm]
                solved = sum(r["solved"] for r in rs)
                early = sum(not r["solved"] and r["calls"] < BUDGET for r in rs)
                spent = sum(r["calls"] for r in rs) / len(rs)
                print(f"    {a:24s} solved {100 * solved / len(rs):5.1f}%  pushes spent {spent:5.2f}  stopped early "
                      f"unsolved {100 * early / len(rs):5.1f}%")
                out[f"{name}/immovable/{a}"] = dict(n=len(rs), solved=solved, mean_pushes=spent, stopped_early=early)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
