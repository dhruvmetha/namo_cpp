#!/usr/bin/env python3
"""Is a lost opener only a depth-grid problem? Same contact, other depth, from saved flip_check.py outcomes.

A push is (object, edge, depth): the contact is (object, edge), and depth 0-4 sets how long the car pushes. Every
contact in the pool has all five depths. Two reports, no new simulation:

1. Recovery, per world and tier. A lost opener opens in the frozen rerun and not in the world. It is recovered
   by a longer push if the same contact opens in the world at a greater depth, by a shorter push if at a smaller
   one. Per problem that lost every nominal opener: does some depth at a nominal opener's contact open in the
   world, and does any push at all. For each lost opener the pushed block's mass in that world (variant manifest)
   says whether it got heavier or lighter than today's 0.1 kg; the split is printed when both occur.
2. Travel window at nominal, per tier. At each contact with an opener: the opening depths, their travel range,
   the travel step between adjacent depths there, and whether the opening depths are contiguous. Per problem the
   best contact is the one with the most opening depths. A contact that opens only at depth 4 needs more travel
   than depth 3 gives; the grid has no longer push, so a block that travels less (heavier) cannot reach it there.

Usage: python scripts/hidden_physics/depth_recovery.py <merged flip dir>/results <start_poses.json> \
    <variants manifest.jsonl> --worlds bm005 bm020 ... [--json out.json]
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

TIERS = ("easy", "medium", "hard")
NOMINAL_MASS = 0.1


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else float("nan")


def pct(a, b):
    return 100 * a / b if b else float("nan")


def recovery(group, world, masses):
    lost = dict(n=0, longer=0, shorter=0, any=0, depth0=0, depth4=0)
    split = defaultdict(lambda: dict(n=0, longer=0, shorter=0))
    wiped = dict(n=0, same_contact=0, any_push=0)
    for p in group:
        frozen, runs = p["runs"]["frozen"], p["runs"][world]
        at = {tuple(r["action"]): i for i, r in enumerate(frozen)}
        nominal = [tuple(r["action"]) for r in frozen if r["opened"]]
        if not nominal:
            continue
        for o, e, d in nominal:
            if runs[at[(o, e, d)]]["opened"]:
                continue
            opens = [k for k in range(5) if runs[at[(o, e, k)]]["opened"]]
            longer, shorter = any(k > d for k in opens), any(k < d for k in opens)
            lost["n"] += 1
            lost["longer"] += longer
            lost["shorter"] += shorter
            lost["any"] += longer or shorter
            lost["depth0"] += d == 0
            lost["depth4"] += d == 4
            mass = masses.get((world, p["index"]), {}).get(o, NOMINAL_MASS)
            side = "heavier" if mass > NOMINAL_MASS + 1e-9 else "lighter" if mass < NOMINAL_MASS - 1e-9 else "same"
            split[side]["n"] += 1
            split[side]["longer"] += longer
            split[side]["shorter"] += shorter
        if not any(runs[at[a]]["opened"] for a in nominal):
            wiped["n"] += 1
            contacts = {(o, e) for o, e, _ in nominal}
            wiped["same_contact"] += any(runs[at[(o, e, k)]]["opened"] for o, e in contacts for k in range(5))
            wiped["any_push"] += any(r["opened"] for r in runs)
    return lost, dict(split), wiped


def window(group, starts):
    rows = []
    for p in group:
        start = starts[str(p["index"])]
        contacts = defaultdict(dict)
        for r in p["runs"]["frozen"]:
            o, e, d = r["action"]
            x0, y0, _ = start[o]
            contacts[(o, e)][d] = (1000 * math.hypot(r["pose"][0] - x0, r["pose"][1] - y0), r["opened"])
        best, travels = None, []
        for c, v in contacts.items():
            opens = [d for d in range(5) if v[d][1]]
            if not opens:
                continue
            travels += [v[d][0] for d in opens]
            steps = [v[d + 1][0] - v[d][0] for d in range(4)]
            here = dict(count=len(opens), contiguous=opens == list(range(opens[0], opens[-1] + 1)),
                        range_mm=v[opens[-1]][0] - v[opens[0]][0], step_mm=median(steps),
                        top=opens == [4], bottom=opens == [0], ratio_34=v[3][0] / v[4][0] if v[4][0] > 1 else None,
                        low=v[opens[0]][0], high=v[opens[-1]][0])
            if best is None or here["count"] > best["count"]:
                best = here
        if best:
            rows.append(dict(index=p["index"], travel_min=min(travels), travel_max=max(travels), best=best,
                             single_everywhere=all(sum(v[d][1] for d in range(5)) <= 1 for v in contacts.values())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("starts", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--worlds", nargs="+", required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    problems = [json.loads(p.read_text()) for p in sorted(args.results.glob("problem_*.json"))]
    starts = json.loads(args.starts.read_text())
    masses = {}
    for line in args.manifest.read_text().splitlines():
        entry = json.loads(line)
        if entry["variant"] in args.worlds:
            masses[(entry["variant"], entry["index"])] = {b: v["mass"] for b, v in entry["blocks"].items()}
    out = {}
    print("1. Lost nominal openers recovered at the same contact (object, edge) by another depth")
    for tier in TIERS:
        group = [p for p in problems if p["difficulty"] == tier]
        print(f"\n{tier}: {len(group)} problems")
        print(f"  {'world':10s} {'lost':>6s} {'longer':>7s} {'shorter':>8s} {'any':>6s} {'depth0':>7s} {'depth4':>7s} | "
              f"{'lost all':>8s} {'same contact':>12s} {'any push':>9s}")
        for world in args.worlds:
            lost, split, wiped = recovery(group, world, masses)
            out[f"recovery/{tier}/{world}"] = dict(lost=lost, split=split, wiped=wiped)
            print(f"  {world:10s} {lost['n']:6d} {pct(lost['longer'], lost['n']):6.1f}% {pct(lost['shorter'], lost['n']):7.1f}% "
                  f"{pct(lost['any'], lost['n']):5.1f}% {pct(lost['depth0'], lost['n']):6.1f}% {pct(lost['depth4'], lost['n']):6.1f}% | {wiped['n']:8d} "
                  f"{pct(wiped['same_contact'], wiped['n']):11.1f}% {pct(wiped['any_push'], wiped['n']):8.1f}%")
            if len([s for s in split if split[s]["n"]]) > 1:
                print("  " + " " * 10 + "  ".join(f"{s}: {v['n']} lost, longer {pct(v['longer'], v['n']):.1f}% shorter "
                                                  f"{pct(v['shorter'], v['n']):.1f}%" for s, v in sorted(split.items())))
    print("\n2. Travel window of nominal openers (frozen rerun), best contact = most opening depths")
    for tier in TIERS:
        rows = window([p for p in problems if p["difficulty"] == tier], starts)
        n = len(rows)
        counts = defaultdict(int)
        for r in rows:
            counts[min(r["best"]["count"], 3)] += 1
        single = [r["best"] for r in rows if r["best"]["count"] == 1]
        s = dict(problems=n, best_contact_depths={k: counts[k] for k in (1, 2, 3)},
                 single_depth_everywhere=sum(r["single_everywhere"] for r in rows),
                 travel_range_mm_median=median(r["travel_max"] - r["travel_min"] for r in rows),
                 best_range_mm_median=median(r["best"]["range_mm"] for r in rows),
                 step_mm_median=median(r["best"]["step_mm"] for r in rows),
                 contiguous=mean(r["best"]["contiguous"] for r in rows),
                 single_top=sum(b["top"] for b in single), single_bottom=sum(b["bottom"] for b in single),
                 top_ratio_34_median=median(b["ratio_34"] for b in single if b["top"] and b["ratio_34"] is not None))
        out[f"window/{tier}"] = dict(s, problems_detail=rows)
        print(f"\n{tier}: {n} problems with a nominal opener")
        print(f"  best contact opens at 1 depth {counts[1]}, 2 depths {counts[2]}, 3+ depths {counts[3]}; "
              f"every contact single-depth {s['single_depth_everywhere']}")
        print(f"  opener travel range over the problem (max - min) median {s['travel_range_mm_median']:.1f} mm; "
              f"at the best contact {s['best_range_mm_median']:.1f} mm; adjacent-depth step there median {s['step_mm_median']:.1f} mm")
        print(f"  opening depths contiguous at the best contact {100 * s['contiguous']:.0f}%; single-depth best contacts: "
              f"only depth 4 (the longest push) {s['single_top']}, only depth 0 {s['single_bottom']}, "
              f"a middle depth {len(single) - s['single_top'] - s['single_bottom']}")
        print(f"  for the depth-4-only ones, travel at depth 3 / travel at depth 4 (nominal) median {s['top_ratio_34_median']:.2f}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
