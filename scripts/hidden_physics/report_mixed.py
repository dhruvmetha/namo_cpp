#!/usr/bin/env python3
"""Robustness of the one-push useful set across mixed hidden-physics worlds, and where SPAR's first pick lands.

Inputs: flip_check.py results run on the mixed worlds (frozen + mixNN), and first_pick.py scores.
For every first push, k = the number of mixed worlds in which it opens. Per tier:
- the frozen world's openers split into robust (open in >= 9 of the worlds), fragile and never;
- per problem: the most robust push available, and whether some push opens in every world;
- the share of worlds that still have any opener;
- SPAR's first pick (per seed, the first maximum of its score, as the ppn loop executes it): does it open
  in the frozen world, and in how many mixed worlds; against a uniformly random push from the same pool
  (its exact expectation) and the most robust push available (an oracle that knows the physics).

Usage: python scripts/hidden_physics/report_mixed.py <flip results dir> <first_pick dir> [--json out.json]
"""

import argparse
import json
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flips", type=Path)
    parser.add_argument("picks", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    problems = [json.loads(p.read_text()) for p in sorted(args.flips.glob("problem_*.json"))]
    problems = [p for p in problems if not p.get("error")]
    picks = {json.loads(p.read_text())["index"]: json.loads(p.read_text()) for p in sorted(args.picks.glob("problem_*.json"))}
    out = {}
    print(f"{len(problems)} problems with flip results, {len(picks)} with SPAR scores")
    for tier in TIERS:
        group = [p for p in problems if p["difficulty"] == tier]
        if not group:
            continue
        worlds = sorted(w for w in group[0]["runs"] if w.startswith("mix"))
        W = len(worlds)
        robust = fragile = never = openers = 0
        best_k, all_world, world_solvable = [], 0, []
        spar = {s: dict(frozen=[], k=[]) for s in ("s1", "s2", "s3")}
        rand_frozen, rand_k, oracle_k, opener_k = [], [], [], []  # opener_k: per problem, its openers' mean
        for p in group:
            frozen = p["runs"]["frozen"]
            ks = [sum(p["runs"][w][i]["opened"] for w in worlds) for i in range(len(frozen))]
            here = [k / W for a, k in zip(frozen, ks) if a["opened"]]
            if here:
                opener_k.append(mean(here))
            for a, k in zip(frozen, ks):
                if a["opened"]:
                    openers += 1
                    robust += k >= W - 1
                    fragile += 0 < k < W - 1
                    never += k == 0
            best_k.append(max(ks))
            all_world += max(ks) == W
            world_solvable.append(mean(any(p["runs"][w][i]["opened"] for i in range(len(frozen))) for w in worlds))
            rand_frozen.append(mean(a["opened"] for a in frozen))
            rand_k.append(mean(ks) / W)
            oracle_k.append(max(ks) / W)
            if p["index"] in picks:
                key = {tuple(a["action"]): (a["opened"], k) for a, k in zip(frozen, ks)}
                for seed, pool in picks[p["index"]]["pools"].items():
                    top = max(pool, key=lambda c: c[3])  # first maximum, as the policy loop takes it
                    opened, k = key[tuple(top[:3])]
                    spar[seed]["frozen"].append(opened)
                    spar[seed]["k"].append(k / W)
        n = len(group)
        s = dict(problems=n, worlds=W, frozen_openers=openers, robust=robust, fragile=fragile, never=never,
                 problems_with_all_world_push=all_world, mean_best_k=mean(best_k),
                 world_has_opener=mean(world_solvable), random_frozen=mean(rand_frozen), random_mixed=mean(rand_k),
                 oracle_mixed=mean(oracle_k), mean_opener_mixed=mean(opener_k),
                 spar={seed: dict(frozen=mean(v["frozen"]), mixed=mean(v["k"]), n=len(v["k"])) for seed, v in spar.items()})
        out[tier] = s
        print(f"\n{tier}: {n} problems, {W} mixed worlds, {openers} openers in the frozen world")
        print(f"  frozen openers that open in >= {W - 1}/{W} worlds {100 * robust / max(1, openers):.1f}%, "
              f"in some {100 * fragile / max(1, openers):.1f}%, in none {100 * never / max(1, openers):.1f}%")
        print(f"  problems with a push that opens in all {W} worlds: {all_world}/{n}; "
              f"share of worlds with any one-push opener: {100 * s['world_has_opener']:.1f}%")
        print(f"  first push opens, frozen world / mixed worlds (mean over worlds):")
        for seed, v in s["spar"].items():
            print(f"    SPAR {seed}: {100 * v['frozen']:5.1f}% / {100 * v['mixed']:5.1f}%  (n={v['n']})")
        print(f"    Random push (expected): {100 * s['random_frozen']:5.1f}% / {100 * s['random_mixed']:5.1f}%")
        print(f"    a random frozen opener of the problem: 100.0% / {100 * s['mean_opener_mixed']:5.1f}%")
        print(f"    oracle (most robust push): {100 * s['oracle_mixed']:5.1f}% of worlds")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
