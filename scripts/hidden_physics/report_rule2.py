#!/usr/bin/env python3
"""Rule 2 of EXP-2026-12-14 (Q2): SPAR and Random closed loop against the frozen scene, on the problems the two-push
oracle solves in each world.

Reads the same rows as report_policy.py (<results>/<world>/<arm>/problem_NNNN.jsonl, several roots allowed). For each
level (one world, or a whole-scene family pooled over its worlds), horizon and tier, per arm family (SPAR = nfle seeds,
Random = random seeds), on the problem-worlds the oracle file marks solvable within two pushes, with door-immovable
problem-worlds left out (rule 4):
- success within 10 pushes in the world and in the frozen run of the same seed on the same problems; drop = frozen
  minus world, in points;
- mean pushes (unsolved counted at 10) in both; rise = world minus frozen;
- a two-sided sign test on per-problem solved/unsolved, each world run paired with the frozen run of the same problem
  and seed; for a pooled family every world counts, so the frozen run is reused once per world;
- the row verdict: "problem" if the drop is >= 10 points with p < 0.01, or the rise is >= 1 push (rule 2a);
  "no problem" if the drop is < 5 and the rise < 0.5 (rule 2b); otherwise "partial". A level is "no problem" only if
  every row is.
--all-problems W repeats the table for world W on every problem, oracle ignored. Door-immovable problem-worlds
(--manifest) get their own section: runs, share solved, mean pushes spent, share that stopped before the budget unsolved.

Usage: python scripts/hidden_physics/report_rule2.py <results> [<results> ...] --oracle oracle_2push_v2.json
    --manifest <variants>/manifest.jsonl [--level NAME:w1,w2 ...] [--all-problems dm050] [--json out.json]
"""

import argparse
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from report_policy import BUDGET, TIERS, family, read

FAMILIES = ("SPAR", "Random")


def sign_test(losses, gains):
    """Two-sided exact binomial sign test on the discordant pairs."""
    n, k = losses + gains, min(losses, gains)
    if n == 0:
        return 1.0
    tail = sum(_comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def _comb(n, k):
    from math import comb
    return comb(n, k)


def verdict(drop, p, rise):
    if (drop >= 10 and p < 0.01) or rise >= 1:
        return "problem"
    if drop < 5 and rise < 0.5:
        return "no problem"
    return "partial"


def compare(pairs):
    """pairs: list of ((solved, calls) in the world, (solved, calls) in frozen)."""
    n = len(pairs)
    sw = sum(w[0] for w, _ in pairs) / n
    sf = sum(f[0] for _, f in pairs) / n
    mw = sum(w[1] if w[0] else BUDGET for w, _ in pairs) / n
    mf = sum(f[1] if f[0] else BUDGET for _, f in pairs) / n
    losses = sum(f[0] and not w[0] for w, f in pairs)
    gains = sum(w[0] and not f[0] for w, f in pairs)
    p = sign_test(losses, gains)
    drop, rise = 100 * (sf - sw), mw - mf
    return dict(pairs=n, success_frozen=100 * sf, success_world=100 * sw, drop=drop, mean_frozen=mf, mean_world=mw,
                rise=rise, losses=losses, gains=gains, p=p, verdict=verdict(drop, p, rise))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--level", action="append", default=[], help="NAME:world1,world2,... (default: every world, "
                        "whole-scene families pooled)")
    parser.add_argument("--all-problems", action="append", default=[])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    oracle = json.loads(args.oracle.read_text())
    immovable = set()
    for line in args.manifest.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("door_immovable"):
            immovable.add((entry["variant"], entry["index"]))

    paths = [p for root in args.results for d in sorted(root.iterdir()) if d.is_dir() for p in d.glob("*/problem_*.jsonl")]
    runs = {}  # (world, arm, index) -> (solved, calls)
    meta = {}  # index -> (horizon, tier)
    with Pool(args.workers) as pool:
        for world, arm, index, row in pool.imap_unordered(read, paths, chunksize=256):
            if (world, arm, index) in runs:
                raise ValueError(f"{world}/{arm}/{index} found twice")
            runs[(world, arm, index)] = (row["solved"], row["calls"])
            meta[index] = (row["horizon"], row["difficulty"])
    worlds = sorted({w for w, _, _ in runs} - {"frozen"})
    arms = sorted({a for _, a, _ in runs})
    problems = sorted(meta)
    missing = [(w, a, i) for w in worlds + ["frozen"] for a in arms for i in problems if (w, a, i) not in runs]
    print(f"{len(runs)} runs, {len(worlds)} worlds + frozen, {len(arms)} arms, {len(problems)} problems; "
          f"missing runs {len(missing)}")
    if missing:
        raise ValueError(f"missing runs, first {missing[:5]}")

    if args.level:
        levels = [(g.split(":")[0], g.split(":")[1].split(",")) for g in args.level]
    else:
        pooled = defaultdict(list)
        levels = []
        for w in worlds:
            if w[:2] in ("wm", "wc", "ww", "wb"):
                pooled[w[:2]].append(w)
            else:
                levels.append((w, [w]))
        levels += sorted(pooled.items())

    def table(name, ws, use_oracle):
        out = {}
        for horizon in (1, 2):
            for tier in TIERS:
                idx = [i for i in problems if meta[i] == (horizon, tier)]
                cells = [(w, i) for w in ws for i in idx if (w, i) not in immovable
                         and (not use_oracle or oracle[f"{i}|{w}"])]
                for fam in FAMILIES:
                    pairs = [(runs[(w, a, i)], runs[("frozen", a, i)]) for a in arms if family(a) == fam
                             for w, i in cells]
                    if pairs:
                        out[f"{horizon}push/{tier}/{fam}"] = dict(compare(pairs), problem_worlds=len(cells),
                                                                   of=len(idx) * len(ws))
        return out

    def show(name, ws, res, label):
        print(f"\n== {name} ({','.join(ws) if len(ws) <= 3 else f'{len(ws)} worlds pooled'}) {label}")
        print(f"  {'row':22s} {'problem-worlds':>15s} {'success fz->w':>15s} {'drop':>6s} {'mean fz->w':>12s} "
              f"{'rise':>6s} {'lost/won':>9s} {'p':>9s}  verdict")
        for key, r in res.items():
            print(f"  {key:22s} {r['problem_worlds']:>7d} of {r['of']:<5d} {r['success_frozen']:6.1f}->{r['success_world']:5.1f}"
                  f" {r['drop']:+6.1f} {r['mean_frozen']:5.2f}->{r['mean_world']:5.2f} {r['rise']:+6.2f} "
                  f"{r['losses']:>4d}/{r['gains']:<4d} {r['p']:9.1e}  {r['verdict']}")
        for fam in FAMILIES:
            vs = [r["verdict"] for k, r in res.items() if k.endswith(fam)]
            level = "problem" if "problem" in vs else "no problem" if all(v == "no problem" for v in vs) else "partial"
            print(f"  level verdict {fam}: {level}  (rows: {vs.count('problem')} problem, "
                  f"{vs.count('partial')} partial, {vs.count('no problem')} no problem)")

    report = {}
    for name, ws in levels:
        if all((w, i) in immovable for w in ws for i in problems):
            continue  # every door object immovable (dm500): reported in the immovable section only
        res = table(name, ws, True)
        report[f"oracle/{name}"] = res
        show(name, ws, res, "on oracle-solvable problem-worlds, door-immovable left out")
    for w in args.all_problems:
        res = table(w, [w], False)
        report[f"all/{w}"] = res
        show(w, [w], res, "on every problem (oracle ignored)")

    print("\n== door-immovable problem-worlds (rule 4): pushes spent before the run ended")
    print(f"  {'group':6s} {'row':22s} {'runs':>6s} {'solved':>7s} {'pushes spent':>13s} {'unsolved: pushes':>17s} "
          f"{'stopped early unsolved':>23s}")
    for name, ws in levels:
        cells_all = [(w, i) for w in ws for i in problems if (w, i) in immovable]
        if not cells_all:
            continue
        for horizon in (1, 2):
            for tier in TIERS:
                cells = [(w, i) for w, i in cells_all if meta[i] == (horizon, tier)]
                for fam in FAMILIES:
                    rs = [runs[(w, a, i)] for a in arms if family(a) == fam for w, i in cells]
                    if not rs:
                        continue
                    uns = [c for s, c in rs if not s]
                    r = dict(runs=len(rs), solved=100 * sum(s for s, _ in rs) / len(rs),
                             pushes=sum(c for _, c in rs) / len(rs),
                             unsolved_pushes=sum(uns) / len(uns) if uns else float("nan"),
                             stopped_early=100 * sum(c < BUDGET for c in uns) / len(rs))
                    report[f"immovable/{name}/{horizon}push/{tier}/{fam}"] = r
                    print(f"  {name:6s} {f'{horizon}push/{tier}/{fam}':22s} {r['runs']:6d} {r['solved']:6.1f}% "
                          f"{r['pushes']:13.2f} {r['unsolved_pushes']:17.2f} {r['stopped_early']:22.1f}%")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
