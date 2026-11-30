#!/usr/bin/env python3
"""Certify the two-push problems of the frozen 600 again in each hidden-physics world, split by first push.

The rules are Tri-An's certifier (certify_pooled.py, a verbatim copy of certify_pooled_boundary): the pool
is rank_first_pushes_h2 without scores over the frozen door objects, sorted by (object, edge, depth); a push
counts only if it completes (`done`); it opens at 20% of the target points; a first push that completes
without opening is a valid setup if some finish from where it left the blocks opens, and finishes are tried
in pool order until one does. Two departures, both so the work spreads over many cores (one problem took
19,683 calls, 2.1 hours on one core, in the original certification):
- one unit is (problem, world, a chunk of first pushes), each first push run from the start in its own unit;
  the certifier ran them one after another in one environment, so the solver's warm start differs, which is
  the known sub-millimetre jitter;
- setups are checked even when some first push opens directly (the certifier then stopped); the aggregate
  applies the certifier's rule, so a world where a first push opens counts as a one-push world.
The frozen world reproduces the certificate up to that jitter and the build difference; that is the check.

Usage:
  python scripts/hidden_physics/map_2push.py --problems <input/one_keyhole> --variants <dir> --config <yaml> \
      --post-restore-ids ids.json --out <dir> --world frozen --world mix00 ... [--only-index 300 ...] \
      [--chunk 6] [--shard 0 --nshards 200] [--workers 32]
Writes <out>/<world>/problem_NNNN/roots_AAA_BBB.json.
"""

import argparse
import json
import math
import multiprocessing
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/hidden_physics", REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python",
             REPO / "build_python"):
    sys.path.insert(0, str(path))


def unit(problems, row, world, variant, first, last, config, primitives, post_restore, destination):
    from types import SimpleNamespace
    from certify_pooled import CANONICAL_DEPTHS, CANONICAL_MIN_REACHABLE_FRACTION, _step_record
    from run_one_keyhole_frozen import initialize
    from namo.planners.opening.best_first_search import make_action, rank_first_pushes_h2
    from namo.strategies import PrimitiveGoalStrategy

    clock = time.time()
    env, xml, goal, _, start, task, _ = initialize(problems, row, config, post_restore, variant)
    objects = sorted(set(task["boundary_objects"]))
    samples = [[float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0] for p in row["target_samples"]]
    points = [p[:2] for p in samples]
    threshold = max(1, math.ceil(CANONICAL_MIN_REACHABLE_FRACTION * len(points)))
    planner = SimpleNamespace(prim=PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_",
                                                         max_push_steps=CANONICAL_DEPTHS), scorer=None)

    def pool(state, horizon):
        found = rank_first_pushes_h2(planner, env, goal, xml, state, horizon, restrict_obj=tuple(objects),
                                     score=False, region_samples=samples)
        return sorted(found, key=lambda item: (item[0], item[1].edge_idx, item[1].depth))

    def step(item):
        result = env.step(make_action(item[0], item[1]))
        count = int(env.count_reachable_points(points)[0])
        return dict(action=[item[0], int(item[1].edge_idx), int(item[1].depth)], **_step_record(result, count, threshold))

    roots = pool(start, 2)
    records, calls = [], 0
    for item in roots[first:last]:
        env.set_full_state(start)
        record = step(item)
        calls += 1
        if record["done"] and not record["opened"]:
            after = env.get_full_state()
            finishers = pool(after, 1)
            witness, tried = None, 0
            for finish in finishers:
                env.set_full_state(after)
                trial = step(finish)
                tried += 1
                if trial["opened"]:
                    witness = trial["action"]
                    break
            calls += tried
            record.update(setup=witness is not None, witness=witness, finishes_tried=tried, finishes=len(finishers))
        records.append(record)
    out = dict(index=row["index"], problem_id=row["problem_id"], world=world, first=first, last=last,
               roots_total=len(roots), calls=calls, seconds=time.time() - clock, roots=records)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(out) + "\n")
    temporary.replace(destination)
    return row["index"], world, first, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--world", action="append", required=True, help="frozen or a variant name")
    parser.add_argument("--config", required=True)
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--chunk", type=int, default=6)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    variants = {}
    for line in (args.variants / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["variant"] in args.world:
            variants[(entry["variant"], entry["index"])] = dict(entry, root=str(args.variants))
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    indices = args.only_index or [row["index"] for row in rows if row["horizon"] == 2]
    units = []
    for i in indices:
        n = json.loads((args.problems / rows[i]["certificate"]["relative_path"]).read_text())["N"]
        units += [(i, w, a, min(n, a + args.chunk)) for w in args.world for a in range(0, n, args.chunk)]
    random.Random(20261130).shuffle(units)
    units = units[args.shard::args.nshards]

    def path(i, w, a, b):
        return args.out / w / f"problem_{i:04d}" / f"roots_{a:03d}_{b:03d}.json"

    pending = [u for u in units if not path(*u).exists()]
    print(json.dumps(dict(event="start", shard=args.shard, units=len(units), pending=len(pending))), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(unit, args.problems, rows[i], w, None if w == "frozen" else variants[(w, i)], a, b,
                               args.config, args.primitives, post_restore, path(i, w, a, b)) for i, w, a, b in pending]
        for future in as_completed(futures):
            try:
                index, world, first, calls = future.result()
                print(json.dumps(dict(event="saved", index=index, world=world, first=first, calls=calls)), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
