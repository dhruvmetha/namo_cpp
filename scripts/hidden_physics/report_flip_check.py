#!/usr/bin/env python3
"""Summarize flip_check.py results by variant and certificate tier.

Per tier and variant: how many problems changed at all, how many certified openers stopped opening,
how many other pushes started opening, how many problems lost every opener (no one-push solution left)
or gained one, and how far the pushed block ended up from where the frozen scene put it.
The frozen rerun against the certificate is the jitter floor, and com0/mu10 are the control rows.

Usage: python scripts/hidden_physics/report_flip_check.py <results dir> [--json out.json]
"""

import argparse
import json
import math
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def angle(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    problems = [json.loads(path.read_text()) for path in sorted(args.results.glob("problem_*.json"))]
    errors = [(p["index"], p["error"]) for p in problems if p.get("error")]
    problems = [p for p in problems if not p.get("error")]
    variants = sorted({name for p in problems for name in p["runs"] if name != "frozen"})
    stats, skipped = {}, {}
    for tier in TIERS:
        group = [p for p in problems if p["difficulty"] == tier]
        floor = sum(sum(a["opened"] for a in p["runs"]["frozen"]) != p["certified_openers"] for p in group)
        stats[(tier, "frozen")] = dict(problems=len(group), opener_count_differs_from_certificate=floor,
                                       pushes=sum(p["certified_pushes"] for p in group),
                                       openers=sum(a["opened"] for p in group for a in p["runs"]["frozen"]),
                                       certified_openers=sum(p["certified_openers"] for p in group))
        for name in variants:
            rows = [(p, p["runs"][name]) for p in group if isinstance(p["runs"][name], list)]
            skipped[(tier, name)] = len(group) - len(rows)
            changed = lost = gained = openers = pushes = none_left = new_solution = 0
            dpos, dyaw = [], []
            for p, runs in rows:
                frozen = p["runs"]["frozen"]
                a_open = [a["opened"] for a in frozen]
                b_open = [b["opened"] for b in runs]
                lost_here = sum(x and not y for x, y in zip(a_open, b_open))
                gained_here = sum(y and not x for x, y in zip(a_open, b_open))
                changed += bool(lost_here or gained_here)
                lost += lost_here
                gained += gained_here
                openers += sum(a_open)
                pushes += len(a_open)
                none_left += any(a_open) and not any(b_open)
                new_solution += not any(a_open) and any(b_open)
                for a, b in zip(frozen, runs):
                    dpos.append(math.hypot(a["pose"][0] - b["pose"][0], a["pose"][1] - b["pose"][1]) * 1000)
                    dyaw.append(angle(a["pose"][2], b["pose"][2]))
            stats[(tier, name)] = dict(
                problems=len(rows), problems_changed=changed, openers=openers, openers_lost=lost,
                non_openers=pushes - openers, non_openers_gained=gained, problems_no_opener_left=none_left,
                problems_new_opener=new_solution, block_mm_median=quantile(dpos, 0.5), block_mm_p90=quantile(dpos, 0.9),
                block_deg_median=quantile(dyaw, 0.5), block_deg_p90=quantile(dyaw, 0.9))

    print(f"{len(problems)} problems, {len(errors)} not run: " + ", ".join(f"{i} ({e[:60]})" for i, e in errors))
    for tier in TIERS:
        f = stats[(tier, "frozen")]
        print(f"\n{tier}: {f['problems']} problems, {f['pushes']} first pushes, {f['openers']} open in the frozen rerun ({f['certified_openers']} in the certificate); "
              f"frozen rerun opener count differs from the certificate on {f['opener_count_differs_from_certificate']}")
        print(f"{'variant':8s} {'changed':>9s} {'openers lost':>16s} {'others gained':>16s} {'no opener left':>15s} "
              f"{'new opener':>11s} {'block mm med/p90':>17s} {'block deg med/p90':>18s}")
        for name in variants:
            s = stats[(tier, name)]
            n = max(1, s["problems"])
            print(f"{name:8s} {s['problems_changed']:4d}/{s['problems']:<4d} "
                  f"{s['openers_lost']:5d} ({100 * s['openers_lost'] / max(1, s['openers']):4.1f}%) "
                  f"{s['non_openers_gained']:6d} ({100 * s['non_openers_gained'] / max(1, s['non_openers']):4.1f}%) "
                  f"{s['problems_no_opener_left']:15d} {s['problems_new_opener']:11d} "
                  f"{s['block_mm_median']:7.2f}/{s['block_mm_p90']:<8.2f} {s['block_deg_median']:7.2f}/{s['block_deg_p90']:<8.2f}"
                  + (f"  ({skipped[(tier, name)]} copies refused the start)" if skipped[(tier, name)] else ""))
    if args.json:
        args.json.write_text(json.dumps(dict(errors=errors, stats={f"{t}/{v}": s for (t, v), s in stats.items()}), indent=1))


if __name__ == "__main__":
    main()
