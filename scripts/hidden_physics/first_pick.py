#!/usr/bin/env python3
"""SPAR's ranking of every first push of the one-push problems, as the policy loop sees it.

The ppn loop (more_vendor.solve_scene_more, stop_mode="ppn") executes the first maximum of the model
score over `candidates()` at the live state. At the start that state is the certified one in every
hidden-physics copy (same positions, so the same inputs), so one scoring pass per problem and seed gives
the first push SPAR-Policy makes in every world. Joined with flip_check.py, that says whether SPAR's
first pick sits among the pushes that open in most worlds or among the fragile ones.

Usage:
  python scripts/hidden_physics/first_pick.py --problems <input/one_keyhole> --config <namo_config.yaml> \
      --post-restore-ids ids.json --ckpt s1=<path> --ckpt s2=<path> --out <dir> [--workers 8]
Writes <out>/problem_NNNN.json: {seed: [[obj, edge, depth, score], ...] in pool order}.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLANNERS = {}


def score(problems, row, ckpts, config, primitives, post_restore, destination):
    from run_one_keyhole_frozen import initialize
    from namo.planners.opening.best_first_search import candidates
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    env, xml, goal, _, initial, task, _ = initialize(problems, row, config, post_restore)
    out = dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], pools={})
    for seed, ckpt in ckpts.items():
        if ckpt not in PLANNERS:
            planner, device, _ = sandbox._make_planner("model", ckpt, 3)
            assert str(device) == "cpu", device
            planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
            PLANNERS[ckpt] = planner
        pool, _, _ = candidates(PLANNERS[ckpt], env, goal, xml, initial, 10, "model", "mean5", random.Random(7000),
                                restrict_obj=tuple(task["boundary_objects"]), raw=True,
                                region_samples=row["target_samples"])
        out["pools"][seed] = [[o, int(g.edge_idx), int(g.depth), float(q)] for o, g, q in pool]
    destination.write_text(json.dumps(out) + "\n")
    return row["index"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", required=True, type=Path)
    parser.add_argument("--ckpt", action="append", required=True, help="name=path")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.environ["NAMO_CFG"] = args.config
    for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python"):
        sys.path.insert(0, str(path))

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    ckpts = dict(item.split("=", 1) for item in args.ckpt)
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    indices = args.only_index or [row["index"] for row in rows if row["horizon"] == 1]
    pending = [i for i in indices if not (args.out / f"problem_{i:04d}.json").exists()]
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(score, args.problems, rows[i], ckpts, args.config, args.primitives, post_restore,
                               args.out / f"problem_{i:04d}.json") for i in pending]
        for future in as_completed(futures):
            try:
                print(json.dumps(dict(event="saved", index=future.result())), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
