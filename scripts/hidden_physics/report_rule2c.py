#!/usr/bin/env python3
"""Rule 2c of EXP-2026-12-14 for closed-loop arms against a base arm: SPAR's plain policy by default (run 3: the
retry rule), or --base spar_search_nominal with --arm spar_search_updated (run 2: SPAR's search mode). "SPAR" below
means the base arm.

Reads run_one_keyhole_frozen.py or spar_closed_loop.py rows under <results>/<world>/<arm>/problem_NNNN.jsonl (several
roots allowed, a (world, arm, index) found twice is an error), keeping the base arms and the --arm families.

Loss (rule 2a): SPAR's change from the frozen scene to the world, per level, horizon and tier: the success drop in
points with a two-sided sign test on per-problem solved/unsolved, and the rise in mean pushes (unsolved at 10). It
reaches 2a if the drop is >= 10 points with p < 0.01 or the rise is >= 1 push. Rule 2c, as q4_report.py computes it
for identify: the arm holds if, in the world, it wins back at least half of the loss, in success (arm minus SPAR) or
in mean pushes (SPAR minus arm). Below the 2a thresholds the row reads "under 2a" and 2c is not tested.

Seeds pooled the way report_rule2.py pools them: each arm seed is paired with SPAR's run of the same seed (nfle_sK
with <arm>_sK, the same checkpoint), in the world and in the frozen scene, and every (problem-world, seed) is one pair.
Levels: every door-sweep world on its own and each whole-scene family pooled over its 10 worlds. Every row is read on
the problem-worlds the two-push oracle solves and on all problem-worlds. Door-immovable problem-worlds (--manifest)
are left out of both and reported apart: runs, share solved, mean pushes spent, share that stopped unsolved before
the budget. The card gives run 3 no pass rule for them. With --immovable-half (run 2's rule) an arm holds on such a
row if it spends at most half the pushes the base spends (mean over runs of executed pushes, solved or not).
Frozen cost: each arm against SPAR in the frozen scene, paired by problem and seed.
--provisional marks rows that contain those problems with *, and with ! where the verdict changes without them.

Usage: python scripts/hidden_physics/report_rule2c.py <results> [<results> ...] --oracle oracle_2push_v2.json
    --manifest <variants>/manifest.jsonl --arm retry_contact --arm retry_side [--provisional 303,599]
    [--base spar_search_nominal] [--immovable-half] [--title TEXT] [--markdown out.md] [--json out.json]
"""

import argparse
import json
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from report_policy import BUDGET, TIERS, family, read
from report_rule2 import sign_test

BASE = "SPAR"  # replaced by --base in main()


def seed(arm):
    return int(re.search(r"_s(\d+)", arm).group(1))


def success(runs):
    return 100 * sum(s for s, _ in runs) / len(runs)


def mean(runs):
    return sum(c if s else BUDGET for s, c in runs) / len(runs)


def paired(a, b):
    """Sign test on per-pair solved/unsolved: a worse than b, a better than b."""
    worse = sum(y[0] and not x[0] for x, y in zip(a, b))
    better = sum(x[0] and not y[0] for x, y in zip(a, b))
    return worse, better, sign_test(worse, better)


def rule2c(items):
    """items: list of (arm run in the world, SPAR run in the world, SPAR run in frozen), each (solved, pushes)."""
    arm, spar, frozen = (list(x) for x in zip(*items))
    lost, won, p = paired(spar, frozen)
    drop, rise = success(frozen) - success(spar), mean(spar) - mean(frozen)
    win_s, win_m = success(arm) - success(spar), mean(spar) - mean(arm)
    if (drop >= 10 and p < 0.01) or rise >= 1:
        verdict = "holds" if (drop > 0 and win_s >= drop / 2) or (rise > 0 and win_m >= rise / 2) else "fails"
    else:
        verdict = "under 2a"
    # Share of each loss measure the arm wins back (2c needs 0.5 on either), and how far it is from that line: points
    # of success or pushes of mean still missing. A share exists only where that measure lost something.
    return dict(pairs=len(items), spar_success_frozen=success(frozen), spar_success_world=success(spar),
                spar_mean_frozen=mean(frozen), spar_mean_world=mean(spar), drop=drop, lost=lost, won=won, p=p,
                rise=rise, arm_success=success(arm), arm_mean=mean(arm), win_success=win_s, win_mean=win_m,
                share_success=win_s / drop if drop > 0 else None, share_mean=win_m / rise if rise > 0 else None,
                short_success=drop / 2 - win_s if drop > 0 else None, short_mean=rise / 2 - win_m if rise > 0 else None,
                verdict=verdict)


def keep_arm(path, arms):
    fam = family(path.parent.name)
    return fam == BASE or fam in arms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True, help="arm family compared with SPAR, e.g. retry_side")
    parser.add_argument("--provisional", default="", help="comma-separated problem indices to flag")
    parser.add_argument("--override", type=Path, action="append", default=[],
                        help="result root whose rows replace the same runs from the main roots (303 and 599 from Amarel)")
    parser.add_argument("--base", default="SPAR", help="base arm family: SPAR (nfle_*) or e.g. spar_search_nominal")
    parser.add_argument("--immovable-half", action="store_true",
                        help="door-immovable rows: an arm holds if it spends at most half the base's pushes (run 2)")
    parser.add_argument("--title", default="Run 3, retry rule: rule 2c against SPAR's plain policy")
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    global BASE
    BASE = args.base
    name_of = lambda f: "SPAR" if f == "SPAR" else f"`{f}`"
    B = name_of(BASE)

    oracle = json.loads(args.oracle.read_text())
    immovable = {(e["variant"], e["index"]) for e in map(json.loads, args.manifest.read_text().splitlines())
                 if e.get("door_immovable")}
    provisional = {int(i) for i in args.provisional.split(",") if i}

    paths = [p for root in args.results for d in sorted(root.iterdir()) if d.is_dir()
             for p in d.glob("*/problem_*.jsonl") if keep_arm(p, args.arm)]
    runs, meta = {}, {}
    with Pool(args.workers) as pool:
        for world, arm, index, row in pool.imap_unordered(read, paths, chunksize=512):
            key = (world, family(arm), seed(arm), index)
            if key in runs:
                raise ValueError(f"{world}/{arm}/{index} found twice")
            runs[key] = (row["solved"], row["calls"])
            meta[index] = (row["horizon"], row["difficulty"])
        # Each override row must replace exactly one run the main roots already hold.
        over = [p for root in args.override for d in sorted(root.iterdir()) if d.is_dir()
                for p in d.glob("*/problem_*.jsonl") if keep_arm(p, args.arm)]
        replaced = set()
        for world, arm, index, row in pool.imap_unordered(read, over, chunksize=512):
            key = (world, family(arm), seed(arm), index)
            if key not in runs or key in replaced:
                raise ValueError(f"override {world}/{arm}/{index}: {'no run to replace' if key not in runs else 'found twice'}")
            runs[key] = (row["solved"], row["calls"])
            replaced.add(key)
    worlds = sorted({k[0] for k in runs} - {"frozen"})
    seeds = sorted({k[2] for k in runs if k[1] == BASE})
    problems = sorted(meta)
    fams = [BASE] + args.arm
    missing = [(w, f, s, i) for w in worlds + ["frozen"] for f in fams for s in seeds for i in problems
               if (w, f, s, i) not in runs]
    if missing:
        raise ValueError(f"{len(missing)} missing runs, first {missing[:5]}")

    pooled, levels = defaultdict(list), []
    for w in worlds:
        if w[:2] in ("wm", "wc", "ww", "wb"):
            pooled[w[:2]].append(w)
        else:
            levels.append((w, [w]))
    levels += sorted(pooled.items())

    out, md = {}, []
    md.append(f"# {args.title}\n")
    md.append(f"Generated by `scripts/hidden_physics/report_rule2c.py` from {', '.join(f'`{r}`' for r in args.results)}"
              + (f", with {len(replaced)} runs of problems {sorted({k[3] for k in replaced})} replaced from "
                 f"{', '.join(f'`{r}`' for r in args.override)}" if replaced else "") + ". "
              f"{len(runs)} runs: {len(worlds)} worlds and the frozen scene, {len(problems)} problems, seeds "
              f"{seeds} pooled (each arm seed paired with {B}'s run of the same seed; one pair per problem-world and "
              f"seed), arms {', '.join(fams)}; 0 missing. Pushes: unsolved runs count 10. Door-immovable problem-worlds "
              f"are left out of the rule 2c tables and reported in their own section."
              + (f" Rows marked * contain problems {sorted(provisional)}, whose rows are provisional; ! marks a "
                 f"verdict that changes when they are left out." if provisional else "") + "\n")

    def items_for(arm, cells, drop_prov=False):
        return [(runs[(w, arm, s, i)], runs[(w, BASE, s, i)], runs[("frozen", BASE, s, i)])
                for s in seeds for w, i in cells if not (drop_prov and i in provisional)]

    counts = defaultdict(lambda: defaultdict(int))
    failing = []
    for reading, use_oracle in (("oracle-solvable", True), ("all problems", False)):
        md.append(f"\n## Rule 2c, {reading}\n")
        md.append(f"Loss = {B} frozen -> world. Win = arm minus {B} in the world (success, points) and {B} minus arm "
                  "(mean pushes). n = pairs (problem-worlds x seeds).\n")
        head = f"| level | row | n | {B} success fz -> w | {B} mean fz -> w | loss: drop (p), rise |"
        sep = "|---|---|---|---|---|---|"
        for arm in args.arm:
            head += f" {arm}: success / mean | {arm} 2c |"
            sep += "---|---|"
        md += [head, sep]
        for name, ws in levels:
            for horizon in (1, 2):
                for tier in TIERS:
                    idx = [i for i in problems if meta[i] == (horizon, tier)]
                    cells = [(w, i) for w in ws for i in idx if (w, i) not in immovable
                             and (not use_oracle or oracle[f"{i}|{w}"])]
                    if not cells:
                        continue
                    row = f"{horizon}push/{tier}"
                    flag = "*" if any(i in provisional for _, i in cells) else ""
                    res = {arm: rule2c(items_for(arm, cells)) for arm in args.arm}
                    r0 = next(iter(res.values()))
                    line = (f"| {name} | {row}{flag} | {r0['pairs']} | {r0['spar_success_frozen']:.1f} -> "
                            f"{r0['spar_success_world']:.1f} | {r0['spar_mean_frozen']:.2f} -> {r0['spar_mean_world']:.2f} |"
                            f" {r0['drop']:+.1f} ({r0['p']:.1e}), {r0['rise']:+.2f} |")
                    for arm, r in res.items():
                        mark = ""
                        if flag:
                            kept = items_for(arm, cells, drop_prov=True)
                            r["verdict_without_provisional"] = rule2c(kept)["verdict"] if kept else None
                            mark = "!" if r["verdict_without_provisional"] != r["verdict"] else ""
                        line += f" {r['arm_success']:.1f} / {r['arm_mean']:.2f} | {r['verdict']}{mark} |"
                        counts[(arm, reading)][r["verdict"]] += 1
                        counts[(arm, reading, "door sweep" if len(ws) == 1 else "whole scene")][r["verdict"]] += 1
                        if mark:
                            counts[(arm, reading)]["changes without provisional"] += 1
                        out[f"{reading}/{name}/{row}/{arm}"] = dict(r, problem_worlds=len(cells), of=len(idx) * len(ws))
                        if r["verdict"] == "fails":
                            failing.append((arm, reading, name, row + flag, r))
                    md.append(line)

    md.append(f"\n## Failing rows: how much of {B}'s loss each arm wins back\n")
    md.append("Rule 2c holds at a share of 0.5 on either measure. Share = win / loss on that measure; short = points of "
              "success (or pushes of mean) still missing to reach 0.5. A dash means that measure lost nothing.\n")
    md += ["| arm | reading | level | row | n | drop (p) | win, share, short (success) | rise | win, share, short (pushes) |",
           "|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda win, share, short, unit: "-" if share is None else f"{win:+.1f}{unit}, {share:.0%}, {short:.1f}{unit}"
    for arm, reading, name, row, r in failing:
        md.append(f"| {arm} | {reading} | {name} | {row} | {r['pairs']} | {r['drop']:+.1f} ({r['p']:.1e}) | "
                  f"{fmt(r['win_success'], r['share_success'], r['short_success'], ' pts')} | {r['rise']:+.2f} | "
                  f"{fmt(r['win_mean'], r['share_mean'], r['short_mean'], '')} |")

    md.append(f"\n## Frozen scene: each arm's cost against {B}\n")
    md.append(f"Paired by problem and seed. Delta = arm minus {B}; p = sign test on per-pair solved/unsolved.\n")
    head, sep = f"| reading | row | n | {B} success / mean |", "|---|---|---|---|"
    for arm in args.arm:
        head += f" {arm}: success / mean | delta success, mean (p) |"
        sep += "---|---|"
    md += [head, sep]
    for reading, use_oracle in (("all problems", False), ("oracle-solvable", True)):
        for horizon in (1, 2):
            for tier in TIERS:
                idx = [i for i in problems if meta[i] == (horizon, tier) and (not use_oracle or oracle[f"{i}|frozen"])]
                spar = [runs[("frozen", BASE, s, i)] for s in seeds for i in idx]
                line = f"| {reading} | {horizon}push/{tier} | {len(spar)} | {success(spar):.1f} / {mean(spar):.2f} |"
                for arm in args.arm:
                    a = [runs[("frozen", arm, s, i)] for s in seeds for i in idx]
                    worse, better, p = paired(a, spar)
                    line += (f" {success(a):.1f} / {mean(a):.2f} | {success(a) - success(spar):+.1f}, "
                             f"{mean(a) - mean(spar):+.2f} ({p:.1e}) |")
                    out[f"frozen/{reading}/{horizon}push/{tier}/{arm}"] = dict(
                        n=len(a), spar_success=success(spar), spar_mean=mean(spar), arm_success=success(a),
                        arm_mean=mean(a), worse=worse, better=better, p=p)
                md.append(line)

    md.append("\n## Door-immovable problem-worlds\n")
    md.append("Runs, share solved, mean pushes spent before the run ended, share that stopped unsolved before the "
              "budget. " + (f"An arm holds if it spends at most half the pushes {B} spends (ratio = arm spent / {B} "
                            "spent, holds at 0.5 or below).\n" if args.immovable_half else
                            "The card sets no pass rule for run 3 here.\n"))
    head, sep = "| level | row | runs |", "|---|---|---|"
    for f in fams:
        head += f" {f}: solved / spent / stopped early |"
        sep += "---|"
    if args.immovable_half:
        for arm in args.arm:
            head += f" {arm}: ratio | {arm}: half rule |"
            sep += "---|---|"
    md += [head, sep]
    for name, ws in levels:
        cells_all = [(w, i) for w in ws for i in problems if (w, i) in immovable]
        for horizon in (1, 2):
            for tier in TIERS:
                cells = [(w, i) for w, i in cells_all if meta[i] == (horizon, tier)]
                if not cells:
                    continue
                line = f"| {name} | {horizon}push/{tier} | {len(cells) * len(seeds)} |"
                spent_of = {}
                for f in fams:
                    rs = [runs[(w, f, s, i)] for s in seeds for w, i in cells]
                    stopped = 100 * sum(not sv and c < BUDGET for sv, c in rs) / len(rs)
                    spent = sum(c for _, c in rs) / len(rs)
                    line += f" {success(rs):.1f}% / {spent:.2f} / {stopped:.1f}% |"
                    out[f"immovable/{name}/{horizon}push/{tier}/{f}"] = dict(runs=len(rs), solved=success(rs),
                                                                             spent=spent, stopped_early=stopped)
                    spent_of[f] = spent
                if args.immovable_half:
                    for arm in args.arm:
                        v = "holds" if spent_of[arm] <= spent_of[BASE] / 2 else "fails"
                        ratio = spent_of[arm] / spent_of[BASE] if spent_of[BASE] else None
                        line += f" {'-' if ratio is None else f'{ratio:.2f}'} | {v} |"
                        out[f"immovable/{name}/{horizon}push/{tier}/{arm}"].update(ratio=ratio, verdict=v)
                        counts[(arm, "door immovable", "door sweep" if len(ws) == 1 else "whole scene")][v] += 1
                md.append(line)

    summary = ["\n## Verdict counts\n", "| arm | reading | levels | holds | fails | under 2a | changes without provisional |",
               "|---|---|---|---|---|---|---|"]
    for arm in args.arm:
        for reading in ("oracle-solvable", "all problems"):
            for scope in ("door sweep", "whole scene", None):
                c = counts[(arm, reading, scope)] if scope else counts[(arm, reading)]
                summary.append(f"| {arm} | {reading} | {scope or 'all'} | {c['holds']} | {c['fails']} | {c['under 2a']} |"
                               f" {c['changes without provisional'] if not scope else ''} |")
        if args.immovable_half:
            for scope in ("door sweep", "whole scene"):
                c = counts[(arm, "door immovable", scope)]
                summary.append(f"| {arm} | door immovable, half rule | {scope} | {c['holds']} | {c['fails']} | - | |")
    md[2:2] = summary
    text = "\n".join(md) + "\n"
    print(text)
    if args.markdown:
        args.markdown.write_text(text)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
