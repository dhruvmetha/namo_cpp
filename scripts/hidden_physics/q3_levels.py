#!/usr/bin/env python3
"""Q3 per level: would knowing the physics before the first push have helped? From flip_check.py results.

Unknown-physics study (card EXP-2026-12-14), one-push problems, first push only. Per problem and level (the truth):
- oracle: some push of the pool opens in the true level (knowing the physics, you pick it);
- best blind: the push that opens in the most OTHER levels of the family, tried in the held-out level (leave one out;
  ties: one that opens in the frozen scene, then pool order), so the blind pick never sees the truth;
- nominal: the share of frozen-scene openers that still open in the level (a nominal opener picked at random).
Q3 reads oracle minus best blind (what advance knowledge buys) and best blind minus nominal (what a physics-aware but
blind pick buys over trusting nominal physics). Same numbers as robust_gap.py, split by level instead of pooled.

--prior LEVEL=WEIGHT,... adds, per tier, the same quantities with the truth drawn from that prior: the blind push
maximizes the prior-weighted share of levels it opens (all prior levels: the best push for someone who knows the prior
but not the level; leave one out: the truth's level dropped and the rest renormalized, as robust_gap.py does over
whole-scene draws), and every rate is averaged over the prior. With the whole-scene mass draw
(dm010=25,dm020=25,dm030=20,dm050=20,dm500=10) this is the door-only counterpart of robust_gap.py on wm00-wm09.

--whole DIR --manifest FILE (with the door mass sweep's results as the folder) builds a door-only twin of every
whole-scene world in DIR: the same draw of the door objects' mass, read from the variant manifest, with every other
block left at nominal mass, its outcomes taken from the matching dm level. robust_gap.py's leave-one-out over the
twins, set against the same over the real whole-scene worlds, isolates what the other blocks' mass changes add.
Problems whose door objects drew different masses have no twin and are skipped in both.

--map2 compact.json [...] --problems <input/one_keyhole> --family dm [--whole-family wm] reads two-push problems from
map2_compact.py output instead of flip results: "opens" becomes "good" (the first push opens or some finish after it
opens, so solved within two pushes); the blind push is a first push, the finish is the best one in the true world.
Ties break by frozen-good, then by the push's name (the compact file keeps no pool order).

Usage:
  python scripts/hidden_physics/q3_levels.py <flip results dir> [...] [--prior dm010=25,dm020=25,...]
  python scripts/hidden_physics/q3_levels.py --map2 <compact.json> [...] --problems <dir> --family dm [--prior ...] [--whole-family wm --manifest ...]
  python scripts/hidden_physics/q3_levels.py <dm results> --whole <wm results> --manifest <variants>/manifest.jsonl
"""

import argparse
import collections
import json
from pathlib import Path


def prior_table(rows, prior):
    """Per tier: prior-weighted oracle, blind (all levels), blind (leave one out), nominal, in %."""
    total = sum(prior.values())
    weight = {w: v / total for w, v in prior.items()}
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        runs = r["runs"]
        n = len(runs["frozen"])
        nominal = [i for i in range(n) if runs["frozen"][i]["opened"]]
        score = lambda i, levels: (sum(weight[w] * runs[w][i]["opened"] for w in levels), runs["frozen"][i]["opened"], -i)
        bayes = max(range(n), key=lambda i: score(i, weight))
        t = out[r["difficulty"]]
        t["oracle"].append(sum(weight[w] * any(runs[w][i]["opened"] for i in range(n)) for w in weight))
        t["bayes"].append(sum(weight[w] * runs[w][bayes]["opened"] for w in weight))
        t["loo"].append(sum(weight[w] * runs[w][max(range(n), key=lambda i: score(i, [v for v in weight if v != w]))]["opened"]
                            for w in weight))
        t["nominal"].append(sum(weight[w] * sum(runs[w][i]["opened"] for i in nominal) / len(nominal) if nominal else 0.0
                                for w in weight))
    return {tier: {k: 100 * sum(v) / len(v) for k, v in t.items()} for tier, t in out.items()}


def loo(runs, worlds):
    """robust_gap.py's oracle and leave-one-out robust push, per world, over the given world names."""
    n = len(runs["frozen"])
    out = []
    for w in worlds:
        others = [v for v in worlds if v != w]
        best = max(range(n), key=lambda i: (sum(runs[v][i]["opened"] for v in others), runs["frozen"][i]["opened"], -i))
        out.append((any(r["opened"] for r in runs[w]), runs[w][best]["opened"]))
    return out


def map2_rows(maps, problems, prefix):
    """Two-push problems as flip-style rows: runs[world] = [{"opened": first push good}] in one fixed push order."""
    manifest = [json.loads(line) for line in (problems / "manifest.jsonl").read_text().splitlines()]
    rows = []
    for r in manifest:
        if r["horizon"] != 2:
            continue
        worlds = ["frozen"] + sorted({k.split("|")[1] for k in maps if k.startswith(f"{r['index']}|{prefix}")})
        pushes = sorted({a for w in worlds for a in maps.get(f"{r['index']}|{w}", {}).get("good", [])}) or ["none"]
        if any(f"{r['index']}|{w}" not in maps for w in worlds):
            continue
        good = {w: set(maps[f"{r['index']}|{w}"]["good"]) for w in worlds}
        rows.append(dict(index=r["index"], difficulty=r["difficulty"],
                         runs={w: [{"opened": a in good[w]} for a in pushes] for w in worlds}))
    return rows


def whole_vs_door(rows, whole, manifest):
    """whole: problem index -> whole-scene runs (flip-style)."""
    doors, masses = {}, {}
    for line in open(manifest):
        m = json.loads(line)
        if m["variant"] == "dm020":
            doors[m["index"]] = sorted(m["blocks"])
        elif m["variant"].startswith("wm"):
            masses[(m["index"], m["variant"])] = {k: v["mass"] for k, v in m["blocks"].items()}
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    skipped = collections.Counter()
    for r in rows:
        if r["index"] not in whole:
            continue
        whole_runs = whole[r["index"]]
        worlds = [w for w in whole_runs if w != "frozen"]
        drawn = [{masses[(r["index"], w)][o] for o in doors[r["index"]]} for w in worlds]
        if any(len(d) != 1 for d in drawn):
            skipped[r["difficulty"]] += 1
            continue
        twin = {"frozen": r["runs"]["frozen"], **{w: r["runs"][f"dm{round(d.pop() * 100):03d}"] for w, d in zip(worlds, drawn)}}
        t = out[r["difficulty"]]
        for key, runs in (("door", twin), ("whole", whole_runs)):
            for oracle, robust in loo(runs, worlds):
                t[key + "_oracle"].append(oracle)
                t[key + "_robust"].append(robust)
    print(f"  whole-scene worlds vs door-only twins (same door draw, other blocks nominal), leave one world out, %:")
    print(f"  tier    n   whole: oracle / robust / gap   door-only: oracle / robust / gap   skipped (doors drew different masses)")
    for tier in ("easy", "medium", "hard"):
        t = out[tier]
        m = {k: 100 * sum(v) / len(v) for k, v in t.items()}
        print(f"  {tier:6s} {len(t['door_oracle']) // 10:3d}   {m['whole_oracle']:5.1f} / {m['whole_robust']:5.1f} / {m['whole_oracle'] - m['whole_robust']:+5.1f}"
              f"        {m['door_oracle']:5.1f} / {m['door_robust']:5.1f} / {m['door_oracle'] - m['door_robust']:+5.1f}      {skipped[tier]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--prior", default=None, help="LEVEL=WEIGHT,... for folders that hold every named level")
    parser.add_argument("--whole", type=Path, default=None, help="whole-scene mass flip results (wm00-wm09)")
    parser.add_argument("--manifest", type=Path, default=None, help="variant manifest.jsonl, for --whole")
    parser.add_argument("--map2", type=Path, nargs="+", default=None, help="map2_compact.py outputs (two-push problems)")
    parser.add_argument("--problems", type=Path, default=None)
    parser.add_argument("--family", default=None, help="world prefix for --map2, e.g. dm")
    parser.add_argument("--whole-family", default=None, help="whole-scene prefix for --map2 with --manifest, e.g. wm")
    args = parser.parse_args()
    prior = dict((k, float(v)) for k, v in (x.split("=") for x in args.prior.split(","))) if args.prior else None
    sources = [(f, None) for f in args.folders]
    if args.map2:
        maps = {k: v for c in args.map2 for k, v in json.loads(c.read_text()).items()}
        sources.append((f"two-push problems, {args.family}", map2_rows(maps, args.problems, args.family)))
    for folder, rows in sources:
        rows = rows if rows is not None else [json.loads(p.read_text()) for p in sorted(folder.glob("problem_*.json"))]
        worlds = [w for w in rows[0]["runs"] if w != "frozen"]
        table = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            runs = r["runs"]
            if not all(isinstance(runs.get(w), list) for w in worlds):
                continue
            n = len(runs["frozen"])
            nominal = [i for i in range(n) if runs["frozen"][i]["opened"]]
            for truth in worlds:
                others = [w for w in worlds if w != truth]
                pick = max(range(n), key=lambda i: (sum(runs[w][i]["opened"] for w in others), runs["frozen"][i]["opened"], -i))
                t = table[(r["difficulty"], truth)]
                t["oracle"].append(any(runs[truth][i]["opened"] for i in range(n)))
                t["blind"].append(runs[truth][pick]["opened"])
                t["nominal"].append(sum(runs[truth][i]["opened"] for i in nominal) / len(nominal) if nominal else 0.0)
        print(f"{folder}: share of problems whose first push opens, %: oracle / best blind / nominal; then oracle-blind, blind-nominal")
        for tier in ("easy", "medium", "hard"):
            for truth in worlds:
                t = table[(tier, truth)]
                if t:
                    o, b, m = (100 * sum(t[k]) / len(t[k]) for k in ("oracle", "blind", "nominal"))
                    print(f"  {tier:6s} {truth:6s} n={len(t['oracle']):3d}  {o:5.1f} / {b:5.1f} / {m:5.1f}   {o - b:+5.1f}  {b - m:+5.1f}")
        if args.whole:
            whole_vs_door(rows, {int(p.stem.split("_")[1]): json.loads(p.read_text())["runs"]
                                 for p in args.whole.glob("problem_*.json")}, args.manifest)
        if args.map2 and args.whole_family:
            whole_vs_door(rows, {r["index"]: r["runs"] for r in map2_rows(maps, args.problems, args.whole_family)}, args.manifest)
        if prior and set(prior) <= set(worlds):
            rows = [r for r in rows if all(isinstance(r["runs"].get(w), list) for w in prior)]
            print(f"  truth drawn from prior {args.prior}: oracle / blind, all levels / blind, leave one out / nominal, %;"
                  f" then oracle minus each blind")
            for tier, t in sorted(prior_table(rows, prior).items(), key=lambda x: ("easy", "medium", "hard").index(x[0])):
                print(f"  {tier:6s} {t['oracle']:5.1f} / {t['bayes']:5.1f} / {t['loo']:5.1f} / {t['nominal']:5.1f}"
                      f"   {t['oracle'] - t['bayes']:+5.1f}  {t['oracle'] - t['loo']:+5.1f}")


if __name__ == "__main__":
    main()
