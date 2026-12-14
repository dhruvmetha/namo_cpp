#!/usr/bin/env python3
"""Compact map_2push.py output: per (problem, world), which first pushes open and which are good.

Unknown-physics study (card EXP-2026-12-14). A first push is good in a world if it opens the passage or is a valid
setup there (some finish from where it left the blocks opens), so a good first push = solved within two pushes
(report_map2.good). Reads complete problems only (report_map2.load). Writes one JSON:
{"<index>|<world>": {"n": pool size, "opened": ["object,edge,depth", ...], "good": [...]}}.
Used for the two-push oracle file of closed_loop.py --oracle and the Q1/Q3 tables on two-push problems.

Usage: python scripts/hidden_physics/map2_compact.py <map dir> [<map dir> ...] --out compact.json [--workers 32]
"""

import argparse
import json
from pathlib import Path

from report_map2 import good, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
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
