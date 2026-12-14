#!/usr/bin/env python3
"""Q4 report: closed-loop identify-then-plan against the nominal-belief planner, with rule 2c of card EXP-2026-12-14.

Reads closed_loop.py outputs (one problem_NNNN.json per problem). Per true world, tier and horizon (one-push and
two-push problems apart), for both arms: success (solved within the budget), mean pushes (unsolved runs counted at the
budget), solved within k for k = 1..budget, and identify's stop reasons, with its give-ups split by whether the
two-push oracle (map2_compact.py --oracle-from) or the nominal-belief planner solves that problem.

Baseline = the nominal-belief planner with the control level as the truth (bit-identical to the frozen scene), on the
same problems, read from --control (the door sweep's output folder, which holds the control truth).
Rule 2a/2c: the nominal-belief planner's loss = its change from the baseline to the world, in success (with a
per-problem two-sided sign test) and in mean pushes. The loss reaches the 2a thresholds if success drops >= 10 points
with p < 0.01, or mean pushes rises >= 1. Then 2c holds if identify-then-plan minus the nominal-belief planner in the
world recovers at least half of that loss, in success or in mean pushes. Computed on problems the two-push oracle solves
in that world (as rule 2 is written) and, with --all-problems, also on every problem.
Immovable door objects (rule 4; levels in --immovable, or whole-scene worlds whose manifest row has door_immovable):
pushes spent before stopping and whether the arm stopped before the budget; 2c holds if identify spends at most half
the nominal-belief planner's pushes.
--pool pools every truth of the folder (whole-scene worlds, identification under a wrong model class since the
candidates vary only the door objects); with --manifest it splits them into door movable and door immovable.

Usage:
  python scripts/hidden_physics/q4_report.py <out dir> --control <out dir> --control-level dm010 --oracle oracle.json
      [--immovable dm500] [--pool --manifest manifest.jsonl] [--all-problems]
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def sign_p(worse, better):
    n = worse + better
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(worse, better) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def stats(runs, budget):
    n = len(runs)
    return dict(n=n, success=100 * sum(r["solved"] for r in runs) / n,
                mean=statistics.mean(r["pushes"] if r["solved"] else budget for r in runs),
                within=[sum(r["solved"] and r["pushes"] <= k for r in runs) for k in range(1, budget + 1)])


def loss(base, world, budget):
    """Nominal-belief planner, baseline -> world, paired by problem: success drop (points), sign test p, mean rise."""
    worse = sum(b["solved"] and not w["solved"] for b, w in zip(base, world))
    better = sum(w["solved"] and not b["solved"] for b, w in zip(base, world))
    sb, sw = stats(base, budget), stats(world, budget)
    return sb["success"] - sw["success"], sign_p(worse, better), sw["mean"] - sb["mean"]


def report(label, items, budget, immovable):
    """items: list of (identify run, nominal run, baseline run, oracle bool)."""
    if not items:
        return
    ide, nom, base = [x[0] for x in items], [x[1] for x in items], [x[2] for x in items]
    if immovable:
        spent = {a: statistics.mean(r["pushes"] for r in rs) for a, rs in (("identify", ide), ("nominal", nom))}
        stopped = {a: sum(r["end"] != "budget" for r in rs) for a, rs in (("identify", ide), ("nominal", nom))}
        ends = {e: sum(r["end"] == e for r in ide) for e in ("opened", "gave_up", "pool_empty", "budget")}
        verdict = "holds" if spent["identify"] <= spent["nominal"] / 2 else "fails"
        print(f"  {label} n={len(items)} IMMOVABLE  pushes spent identify {spent['identify']:.2f} vs nominal {spent['nominal']:.2f};"
              f" stopped before budget identify {stopped['identify']} nominal {stopped['nominal']}; identify ends {ends}; 2c {verdict}")
        return
    si, sn, sb = stats(ide, budget), stats(nom, budget), stats(base, budget)
    ends = {e: sum(r["end"] == e for r in ide) for e in ("opened", "gave_up", "budget", "pool_empty")}
    gave = [x for x in items if x[0]["end"] == "gave_up"]
    print(f"  {label} n={len(items)}  success identify {si['success']:5.1f} nominal {sn['success']:5.1f} baseline {sb['success']:5.1f}"
          f"  mean identify {si['mean']:4.2f} nominal {sn['mean']:4.2f} baseline {sb['mean']:4.2f}")
    print(f"      within k identify {' '.join(map(str, si['within']))} | nominal {' '.join(map(str, sn['within']))}")
    print(f"      identify ends {ends}; gave up on oracle-solvable {sum(x[3] for x in gave)}/{len(gave)},"
          f" on problems the nominal-belief planner solved {sum(x[1]['solved'] for x in gave)}/{len(gave)}")
    for name, keep in (("oracle-solvable", [x for x in items if x[3]]), ("all problems", items)):
        if not keep:
            continue
        drop, p, rise = loss([x[2] for x in keep], [x[1] for x in keep], budget)
        reaches = (drop >= 10 and p < 0.01) or rise >= 1
        rec_s = stats([x[0] for x in keep], budget)["success"] - stats([x[1] for x in keep], budget)["success"]
        rec_m = stats([x[1] for x in keep], budget)["mean"] - stats([x[0] for x in keep], budget)["mean"]
        if reaches:
            holds = (drop > 0 and rec_s >= drop / 2) or (rise > 0 and rec_m >= rise / 2)
            verdict = "2c HOLDS" if holds else "2c FAILS"
        else:
            verdict = "loss under the 2a thresholds, 2c not tested"
        print(f"      {name:15s} n={len(keep):3d}: nominal-belief loss: success -{drop:4.1f} pts (sign p={p:.2g}), mean +{rise:4.2f};"
              f" identify recovers success {rec_s:+5.1f} pts, mean {rec_m:+4.2f}  -> {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--control-level", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--immovable", action="append", default=[])
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--all-problems", action="store_true")
    args = parser.parse_args()
    rows = {r["index"]: r for r in (json.loads(p.read_text()) for p in sorted(args.out.glob("problem_*.json")))}
    control = {r["index"]: r for r in (json.loads(p.read_text()) for p in sorted(args.control.glob("problem_*.json")))}
    oracle = json.loads(args.oracle.read_text())
    door_immovable = {}
    if args.manifest:
        for line in args.manifest.read_text().splitlines():
            m = json.loads(line)
            door_immovable[(m["index"], m["variant"])] = m.get("door_immovable", False)
    budget = next(iter(rows.values()))["budget"]
    truths = next(iter(rows.values()))["truths"]
    missing = sorted(set(range(600)) - set(rows))
    print(f"{args.out}: {len(rows)} problems ({len(missing)} missing: {missing[:10]}), truths {' '.join(truths)}, budget {budget};"
          f" baseline = nominal-belief planner at {args.control_level} from {args.control}")
    groups = defaultdict(list)
    for i, r in rows.items():
        if i not in control:
            continue
        base = control[i]["runs"][f"nominal|{args.control_level}"]
        for t in truths:
            imm = t in args.immovable or door_immovable.get((i, t), False)
            key = (("all" if not args.manifest else ("door immovable" if imm else "door movable")) if args.pool else t, imm)
            groups[(r["horizon"], r["difficulty"]) + key].append(
                (r["runs"][f"identify|{t}"], r["runs"][f"nominal|{t}"], base, oracle[f"{i}|{t}"]))
    for horizon in (1, 2):
        for tier in TIERS:
            for (h, d, name, imm), items in sorted(groups.items(), key=lambda kv: str(kv[0][2])):
                if (h, d) == (horizon, tier):
                    report(f"{horizon}-push {tier:6s} {name}", items, budget, imm)


if __name__ == "__main__":
    main()
