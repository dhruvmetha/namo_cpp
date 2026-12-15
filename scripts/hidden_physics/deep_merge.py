#!/usr/bin/env python3
"""Follow-up run 1 of card EXP-2026-12-14: pair lists for the deep arms, and merged folders that q4_report.py reads.

A deep arm makes the same decisions as its two-push arm until that arm gives up, so only the (problem, true world)
pairs where the two-push arm gave up are rerun. Every other pair keeps the two-push result.

  deep_merge.py pairs <closed_loop_v2/family> <pairs.json>
      {"index": {"identify_deep": [worlds where identify gave up], "nominal_deep": [worlds where nominal gave up]}}
  deep_merge.py merge <closed_loop_v2/family> <deep/family> <out> --identify identify_deep --nominal nominal_deep
      Writes <out>/problem_NNNN.json with runs "identify|w" and "nominal|w" taken from the named arms: a deep arm's
      rerun where one exists, otherwise the two-push arm's run, marked copied=true. Fails if a pair that should
      have been rerun is missing.
  deep_merge.py check <closed_loop_v2/family> <deep/family>
      Pairs where the two-push arm gave up: the deep arm's pushes before its first deep search must be the two-push
      arm's pushes. With closed_loop.py --replay-from that holds by construction unless the replay lost a push;
      the check also counts replayed pushes whose open/closed outcome differs from the recording. Pairs where it did not give
      up (smoke runs rerun every pair): the deep arm's pushes and end must equal the two-push arm's.
"""

import argparse
import json
from pathlib import Path


def load(folder):
    return {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in sorted(Path(folder).glob("problem_*.json"))}


def pairs(old, path):
    out = {}
    for i, r in load(old).items():
        entry = {f"{arm}_deep": [w for w in r["truths"] if r["runs"][f"{arm}|{w}"]["end"] == "gave_up"]
                 for arm in ("identify", "nominal")}
        if any(entry.values()):
            out[str(i)] = entry
    Path(path).write_text(json.dumps(out) + "\n")
    print(f"{len(out)} problems, identify_deep {sum(len(e['identify_deep']) for e in out.values())} pairs, "
          f"nominal_deep {sum(len(e['nominal_deep']) for e in out.values())} pairs -> {path}")


def merge(old, deep, out, identify, nominal):
    deep = load(deep)
    Path(out).mkdir(parents=True, exist_ok=True)
    reran = copied = 0
    for i, r in load(old).items():
        runs = {}
        for w in r["truths"]:
            for slot, arm in (("identify", identify), ("nominal", nominal)):
                base = slot   # the two-push arm the deep arm starts as
                if arm == base:
                    runs[f"{slot}|{w}"] = r["runs"][f"{base}|{w}"]
                    continue
                if r["runs"][f"{base}|{w}"]["end"] == "gave_up":
                    runs[f"{slot}|{w}"] = deep[i]["runs"][f"{arm}|{w}"]   # KeyError = a rerun is missing
                    reran += 1
                else:
                    runs[f"{slot}|{w}"] = dict(r["runs"][f"{base}|{w}"], copied=True)
                    copied += 1
        Path(out, f"problem_{i:04d}.json").write_text(json.dumps(dict(r, runs=runs, merged=dict(
            identify=identify, nominal=nominal))) + "\n")
    print(f"{out}: deep reruns {reran}, two-push runs kept {copied}")


def check(old, deep):
    old, deep = load(old), load(deep)
    same = differ = prefix = drift = lost = flipped = replanned = 0
    for i, d in deep.items():
        for key, run in d["runs"].items():
            arm, w = key.split("|")
            base = old[i]["runs"][f"{arm.removesuffix('_deep')}|{w}"]
            mine, theirs = [s["action"] for s in run["steps"]], [s["action"] for s in base["steps"]]
            if base["end"] == "gave_up":
                n = len(theirs)
                if mine[:n] != theirs:
                    drift += 1
                    print(f"prefix differs: problem {i} {key}: two-push {theirs} -> deep {mine[:n + 1]}")
                elif len(mine) > n and "deep" not in run["steps"][n]:
                    prefix += 1
                    replanned += 1
                    print(f"two-push rule found a plan at the recorded give-up: problem {i} {key}: {mine[n]}")
                else:
                    prefix += 1
                lost += any(s.get("replay_lost") for s in run["steps"])
                flipped += sum(s["opened"] != b["opened"] for s, b in zip(run["steps"], base["steps"]) if s.get("replayed"))
            elif mine == theirs and run["end"] == base["end"]:
                same += 1
            else:
                differ += 1
                print(f"differs: problem {i} {key}: {base['end']} {base['pushes']} -> {run['end']} {run['pushes']}")
    print(f"two-push arm gave up: {prefix} deep runs start with its pushes, {drift} do not; replay lost a recorded "
          f"push in {lost}; {flipped} replayed pushes opened on this machine but not in the recording, or the reverse; "
          f"in {replanned} the two-push rule found a plan at the recorded give-up, so no deep search ran there")
    print(f"two-push arm did not give up: {same} reproduce it, {differ} differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("pairs", "merge", "check"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--identify", default="identify_deep")
    parser.add_argument("--nominal", default="nominal_deep")
    args = parser.parse_args()
    if args.mode == "pairs":
        pairs(*args.paths)
    elif args.mode == "merge":
        merge(*args.paths, args.identify, args.nominal)
    else:
        check(*args.paths)


if __name__ == "__main__":
    main()
