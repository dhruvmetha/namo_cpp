#!/usr/bin/env python3
"""SPAR-Policy and Random-Policy on the 600 in the frozen world and the mixed hidden-physics worlds.

Reads run_one_keyhole_frozen.py rows under <results>/<world>/<arm>/problem_NNNN.jsonl (frozen and mixNN).
In the ppn loop every executed push is one call, so total_calls is the number of pushes executed.
Reports the share solved within 1, 2, 3, 5 and 10 executed pushes, by horizon and tier, per world group,
on the problems every arm finished in every world shown (paired). SPAR is the mean of its seeds.

Usage: python scripts/hidden_physics/report_policy.py <results dir> [--worlds frozen mix00 ...] [--json out.json]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

KS = (1, 2, 3, 5, 10)
TIERS = ("easy", "medium", "hard")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--worlds", nargs="*")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows = defaultdict(dict)  # (world, arm) -> index -> row
    for path in args.results.glob("*/*/problem_*.jsonl"):
        world, arm = path.parent.parent.name, path.parent.name
        r = json.loads(path.read_text().splitlines()[0])
        rows[(world, arm)][r["index"]] = dict(solved=r["solved"], calls=r["total_calls"], horizon=r["horizon"],
                                             difficulty=r["difficulty"])
    worlds = sorted({w for w, _ in rows}, key=lambda w: (w != "frozen", w))
    if args.worlds:
        worlds = [w for w in worlds if w in args.worlds]
    arms = sorted({a for _, a in rows})
    common = set.intersection(*(set(rows[(w, a)]) for w in worlds for a in arms)) if worlds else set()
    complete_worlds = [w for w in worlds]
    print(f"worlds {complete_worlds}; arms {arms}; {len(common)} problems finished by every arm in every world")
    meta = next(iter(rows.values()))
    out = {}
    groups = [("frozen", ["frozen"])] + ([("mixed", [w for w in worlds if w != "frozen"])] if len(worlds) > 1 else [])
    for horizon in (1, 2):
        for tier in TIERS:
            idx = sorted(i for i in common if rows[(worlds[0], arms[0])][i]["horizon"] == horizon
                         and rows[(worlds[0], arms[0])][i]["difficulty"] == tier)
            if not idx:
                continue
            print(f"\n{horizon}-push {tier} ({len(idx)} problems): solved within k executed pushes")
            print(f"  {'arm':24s} {'world':7s} " + " ".join(f"{'@' + str(k):>6s}" for k in KS))
            for name, ws in groups:
                if not ws:
                    continue
                table = {}
                for arm in arms:
                    table[arm] = [100 * sum(rows[(w, arm)][i]["solved"] and rows[(w, arm)][i]["calls"] <= k
                                            for w in ws for i in idx) / (len(ws) * len(idx)) for k in KS]
                spar = [a for a in arms if a.startswith("nfle")]
                if spar:
                    table["SPAR mean of seeds"] = [sum(table[a][j] for a in spar) / len(spar) for j in range(len(KS))]
                for arm, vals in table.items():
                    if arm.startswith("nfle"):
                        continue
                    print(f"  {arm:24s} {name:7s} " + " ".join(f"{v:6.1f}" for v in vals))
                    out[f"{horizon}push/{tier}/{name}/{arm}"] = dict(zip([f"@{k}" for k in KS], vals), n=len(idx), worlds=ws)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
