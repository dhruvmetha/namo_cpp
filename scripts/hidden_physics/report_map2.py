#!/usr/bin/env python3
"""Two-push useful set across hidden-physics worlds, from map_2push.py, and where SPAR's first push lands.

A first push is "good" in a world if it opens the passage itself or is a valid setup there (it completes
and some finish from where it left the blocks opens). Per certified tier and world group (mixNN = centre
of mass and friction, comrNN = the same centre-of-mass shifts with today's friction):
- the frozen world on this build against the certificate (the control);
- the share of worlds where the problem is still solvable in two pushes, and where it became one-push;
- certified setups that stay good in >= 9 of 10 worlds, in some, in none; problems with a first push good
  in every world;
- SPAR's first pick (first_pick.py, per seed): good in the frozen world, and in what share of the worlds;
  against a random first push, a random certified setup, and the best first push the problem has.

Usage: python scripts/hidden_physics/report_map2.py <map2push dir> <first_pick dir> <input/one_keyhole> [--json out]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

TIERS = ("easy", "medium", "hard")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def _read(path):
    text = path.read_text()
    return json.loads(text) if text.strip() else None  # a chunk caught mid-copy; its problem counts as incomplete


def load(root, worlds=None, workers=1):
    """(world, index) -> {action tuple: root record}, only where every chunk of the problem is present.

    worlds limits the read to those world directories; workers > 1 reads files in parallel (GPFS reads one small
    file at a time slowly, so a serial read of a whole set v2 map takes over half an hour)."""
    dirs = [root / w for w in worlds] if worlds is not None else [root]
    pattern = "problem_*/roots_*.json" if worlds is not None else "*/problem_*/roots_*.json"
    paths = [p for d in dirs if d.is_dir() for p in d.glob(pattern)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            records = list(pool.imap_unordered(_read, paths, chunksize=256))
    else:
        records = map(_read, paths)
    chunks = defaultdict(list)
    for r in records:
        if r is not None:
            chunks[(r["world"], r["index"])].append(r)
    out = {}
    for key, parts in chunks.items():
        records = [x for p in parts for x in p["roots"]]
        if len(records) == parts[0]["roots_total"]:
            out[key] = {tuple(x["action"]): x for x in records}
    return out


def good(record):
    return bool(record["opened"] or record.get("setup"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maps", type=Path)
    parser.add_argument("picks", type=Path)
    parser.add_argument("problems", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    rows = {json.loads(l)["index"]: json.loads(l) for l in (args.problems / "manifest.jsonl").read_text().splitlines() if l}
    data = load(args.maps)
    worlds = sorted({w for w, _ in data})
    groups = {"centre of mass + friction (mix)": [w for w in worlds if w.startswith("mix")],
              "centre of mass only (comr)": [w for w in worlds if w.startswith("comr")]}
    out = {}
    for tier in TIERS:
        idx = sorted(i for i, r in rows.items() if r["horizon"] == 2 and r["difficulty"] == tier)
        cert = {i: json.loads((args.problems / rows[i]["certificate"]["relative_path"]).read_text()) for i in idx}
        have_frozen = [i for i in idx if ("frozen", i) in data]
        same = sum(sorted(a for a, x in data[("frozen", i)].items() if x.get("setup") and not x["opened"])
                   == sorted(map(tuple, cert[i]["valid_setups"])) for i in have_frozen)
        print(f"\n2-push {tier}: frozen world on this build reproduces the certificate's setups on {same}/{len(have_frozen)}")
        for name, ws in groups.items():
            ready = [i for i in idx if all((w, i) in data for w in ws + ["frozen"])]
            if not ws or not ready:
                continue
            W = len(ws)
            solvable, one_push, robust, some, none, total, all_world = [], [], 0, 0, 0, 0, 0
            spar = defaultdict(lambda: dict(frozen=[], worlds=[]))
            rand, rand_setup, best = [], [], []
            for i in ready:
                frozen = data[("frozen", i)]
                actions = sorted(frozen)
                k = {a: sum(good(data[(w, i)][a]) for w in ws) for a in actions}
                solvable.append(mean(any(good(x) for x in data[(w, i)].values()) for w in ws))
                one_push.append(mean(any(x["opened"] for x in data[(w, i)].values()) for w in ws))
                for a in map(tuple, cert[i]["valid_setups"]):
                    total += 1
                    robust += k[a] >= W - 1
                    some += 0 < k[a] < W - 1
                    none += k[a] == 0
                all_world += max(k.values()) == W
                rand.append(mean(k[a] / W for a in actions))
                setups = [tuple(a) for a in cert[i]["valid_setups"]]
                rand_setup.append(mean(k[a] / W for a in setups))
                best.append(max(k.values()) / W)
                pick = json.loads((args.picks / f"problem_{i:04d}.json").read_text()) if (args.picks / f"problem_{i:04d}.json").exists() else None
                for seed, pool in (pick or {}).get("pools", {}).items():
                    top = tuple(max(pool, key=lambda c: c[3])[:3])
                    spar[seed]["frozen"].append(good(frozen[top]))
                    spar[seed]["worlds"].append(k[top] / W)
            s = dict(problems=len(ready), worlds=W, still_solvable=mean(solvable), became_one_push=mean(one_push),
                     certified_setups=total, robust=robust, some=some, none=none, problems_with_all_world_push=all_world,
                     random_push=mean(rand), random_certified_setup=mean(rand_setup), best_push=mean(best),
                     spar={seed: dict(frozen=mean(v["frozen"]), worlds=mean(v["worlds"]), n=len(v["worlds"])) for seed, v in spar.items()})
            out[f"{tier}/{name}"] = s
            print(f"  {name}: {len(ready)} problems x {W} worlds")
            print(f"    worlds where the problem is still solvable in two pushes {100 * s['still_solvable']:.1f}%, "
                  f"of which it became one-push {100 * s['became_one_push']:.1f}%")
            print(f"    certified setups good in >= {W - 1}/{W} worlds {100 * robust / max(1, total):.1f}%, in some "
                  f"{100 * some / max(1, total):.1f}%, in none {100 * none / max(1, total):.1f}%; problems with a first push good "
                  f"in every world {all_world}/{len(ready)}")
            for seed, v in sorted(s["spar"].items()):
                print(f"    SPAR {seed} first push good: frozen {100 * v['frozen']:.1f}%, worlds {100 * v['worlds']:.1f}%")
            print(f"    random first push {100 * s['random_push']:.1f}% | random certified setup {100 * s['random_certified_setup']:.1f}% "
                  f"| best first push {100 * s['best_push']:.1f}% of worlds")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
