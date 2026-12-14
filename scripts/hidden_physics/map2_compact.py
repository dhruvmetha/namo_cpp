#!/usr/bin/env python3
"""Compact map_2push.py output: per (problem, world), which first pushes open and which are good.

Unknown-physics study (card EXP-2026-12-14). A first push is good in a world if it opens the passage or is a valid
setup there (some finish from where it left the blocks opens), so a good first push = solved within two pushes
(report_map2.good). Reads complete problems only (report_map2.load). Writes one JSON:
{"<index>|<world>": {"n": pool size, "opened": ["object,edge,depth", ...], "good": [...]}}.
Used for the two-push oracle file of closed_loop.py --oracle and the Q1/Q3 tables on two-push problems.

--oracle-from compact.json [...] --problems <input/one_keyhole> --lost lost_1push.json [...] --out oracle.json writes
closed_loop.py's oracle file instead: {"<index>|<world>": solved within two pushes}. Two-push problems: some first push
is good. One-push problems: True unless the world left the problem with no opener (in a --lost file, flip_post.py's
{world: [index, ...]}), then some first push is good. Every lost problem-world must have a map entry.

Usage:
  python scripts/hidden_physics/map2_compact.py <map dir> [<map dir> ...] --out compact.json [--workers 32]
  python scripts/hidden_physics/map2_compact.py --oracle-from compact.json [...] --problems <dir> --lost lost.json [...] --out oracle.json
"""

import argparse
import json
from pathlib import Path

from report_map2 import good, load


def oracle(compacts, problems, lost_files):
    maps = {k: v for c in compacts for k, v in json.loads(c.read_text()).items()}
    horizon = {r["index"]: r["horizon"] for r in map(json.loads, (problems / "manifest.jsonl").read_text().splitlines())}
    lost = {(i, w) for f in lost_files for w, l in json.loads(f.read_text()).items() for i in l}
    worlds = sorted({k.split("|")[1] for k in maps} | {w for _, w in lost})
    out = {}
    for w in worlds:
        for i, h in horizon.items():
            key = f"{i}|{w}"
            if h == 2:
                out[key] = bool(maps[key]["good"])
            elif (i, w) in lost:
                out[key] = bool(maps[key]["good"])
            else:
                assert key not in maps, key   # a mapped one-push problem must be in a lost file
                out[key] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--oracle-from", type=Path, nargs="+")
    parser.add_argument("--problems", type=Path)
    parser.add_argument("--lost", type=Path, nargs="+")
    args = parser.parse_args()
    if args.oracle_from:
        out = oracle(args.oracle_from, args.problems, args.lost)
        args.out.write_text(json.dumps(out))
        print("wrote", args.out, len(out), "problem-worlds,", sum(out.values()), "solvable within two pushes")
        return
    out = {}
    for root in args.maps:
        data = load(root, worlds=sorted(p.name for p in root.iterdir() if p.is_dir()), workers=args.workers)
        for (world, index), records in data.items():
            name = lambda a: ",".join(map(str, a))
            out[f"{index}|{world}"] = {"n": len(records),
                                       "opened": sorted(name(a) for a, r in records.items() if r["opened"]),
                                       "good": sorted(name(a) for a, r in records.items() if good(r))}
        print(root, len(data), "problem-worlds", flush=True)
    args.out.write_text(json.dumps(out))
    print("wrote", args.out, len(out))


if __name__ == "__main__":
    main()
