#!/usr/bin/env python3
"""Merge flip_check.py outputs that ran in world groups into one directory per world family.

Each source directory holds problem_NNNN.json with its own frozen rerun plus some hidden-physics worlds (Amarel ran
flip_mass_v1 in groups g1-g4; problems Amarel refuses ran on arrakis in the same groups). The merged file keeps the
frozen rerun of the first source that has the problem and every world whose name matches --pattern. Every source's
frozen rerun must open the same pushes as that first one; disagreements are printed, so the jitter between reruns
shows up instead of being hidden by the merge.

Usage: python scripts/hidden_physics/merge_flip.py --out <dir>/results --pattern '^mass\\d\\d$' <src> [<src> ...]
Output files keep flip_check.py's format, so robust_gap.py and report_flip_check.py read them unchanged.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pattern", required=True)
    args = parser.parse_args()

    pattern = re.compile(args.pattern)
    found = defaultdict(list)
    for source in args.sources:
        for path in sorted(source.glob("problem_*.json")):
            found[path.name].append(path)
    args.out.mkdir(parents=True, exist_ok=True)
    worlds_seen, disagree = defaultdict(int), []
    for name, paths in sorted(found.items()):
        parts = [json.loads(p.read_text()) for p in paths]
        merged = {k: v for k, v in parts[0].items() if k != "runs"}
        frozen = parts[0]["runs"]["frozen"]
        merged["runs"] = {"frozen": frozen}
        for path, part in zip(paths, parts):
            other = part["runs"]["frozen"]
            if [a["opened"] for a in other] != [a["opened"] for a in frozen]:
                disagree.append((name, str(path.parent), sum(a["opened"] != b["opened"] for a, b in zip(other, frozen))))
            for world, runs in part["runs"].items():
                if pattern.search(world):
                    merged["runs"][world] = runs
        key = tuple(sorted(merged["runs"]))
        worlds_seen[key] += 1
        (args.out / name).write_text(json.dumps(merged) + "\n")
    print(f"{len(found)} problems merged into {args.out}")
    for key, count in worlds_seen.items():
        print(f"  {count} problems with worlds {list(key)}")
    print(f"frozen reruns that disagree with the first source: {len(disagree)}")
    for item in disagree:
        print(f"  {item[0]} in {item[1]}: {item[2]} pushes differ")


if __name__ == "__main__":
    main()
