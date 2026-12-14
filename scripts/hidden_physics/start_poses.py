#!/usr/bin/env python3
"""Start pose of every door object of the one-push problems, at the certified start.

flip_check.py records where each pushed block ended up, not where it started. Every hidden-physics copy starts from
the same certified qpos, so one pose per problem from the frozen scene gives the start for all worlds, and the travel
of a push is the distance from it to the recorded end pose.

Usage: python scripts/hidden_physics/start_poses.py --problems <input/one_keyhole> --config <yaml> \
    --post-restore-ids ids.json --out poses.json [--workers 4]
Writes {index: {object: [x, y, theta]}}.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python"):
    sys.path.insert(0, str(path))


def poses(problems, row, config, post_restore):
    from run_one_keyhole_frozen import initialize

    env, _, _, _, initial, task, _ = initialize(problems, row, config, post_restore)
    env.set_full_state(initial)
    observation = env.get_observation()
    return row["index"], {obj: [float(v) for v in observation[f"{obj}_pose"][:3]] for obj in sorted(set(task["boundary_objects"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--post-restore-ids", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    rows = [row for row in rows if row["horizon"] == 1]
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        found = dict(pool.map(poses, [args.problems] * len(rows), rows, [args.config] * len(rows), [post_restore] * len(rows)))
    args.out.write_text(json.dumps({str(i): found[i] for i in sorted(found)}, indent=0) + "\n")
    print(f"{len(found)} problems written to {args.out}")


if __name__ == "__main__":
    main()
