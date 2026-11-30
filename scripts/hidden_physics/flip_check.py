#!/usr/bin/env python3
"""Does a hidden-physics copy change what a push does? Rerun every first push of each problem.

For each one-push problem of the frozen 600, every candidate first push (the certificate's
root_evidence, all of them, openers and not) runs once from the certified start in the frozen scene
and once in each hidden-physics copy. A push "flips" when it opens in one and not the other. The
frozen-scene rerun against the certificate gives the jitter floor. Each push also records where the
pushed block ended up, so a shift too small to flip anything still shows as a pose change.

The certified start and the candidate pool come from run_one_keyhole_frozen.initialize and the same
pool Random searches (rank_first_pushes_h2 without scores, frozen door objects). The pool must match
the certificate's root actions exactly, or the problem is reported and skipped.

Usage:
  python scripts/hidden_physics/flip_check.py --problems <input/one_keyhole> --variants <dir> \
      --config <namo_config.yaml> --post-restore-ids ids.json --out <dir> [--variant com40 ...] \
      [--only-index 3 ...] [--shard 0 --nshards 3] [--workers 32]
Writes <out>/problem_NNNN.json per problem.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python"):
    sys.path.insert(0, str(path))


def pose(observation, obj):
    x, y, theta = (float(v) for v in observation[f"{obj}_pose"][:3])
    return [x, y, theta]


def run_pushes(env, initial, pool, points):
    from eval_m3 import goal_open_pts
    from namo.planners.opening.best_first_search import make_action

    out = []
    for obj, goal, _ in pool:
        env.set_full_state(initial)
        step = env.step(make_action(obj, goal))
        observation = env.get_observation()
        rc, _ = env.count_reachable_points(points)
        info = step.info or {}
        out.append(dict(action=[obj, int(goal.edge_idx), int(goal.depth)], opened=bool(goal_open_pts(env, points)),
                        reachable=int(rc), pose=pose(observation, obj), robot=pose(observation, "robot"),
                        failure=str(info.get("failure_reason", ""))))
    return out


def check(problems, row, variants, config, primitives, post_restore):
    from run_one_keyhole_frozen import initialize
    from namo.planners.opening.best_first_search import rank_first_pushes_h2
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    planner, _, _ = sandbox._make_planner("uniform", "", 3)
    planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
    certificate = json.loads((problems / row["certificate"]["relative_path"]).read_text())
    certified = {tuple(e["action"]): bool(e["opened"]) for e in certificate["root_evidence"]}
    points = [p[:2] for p in row["target_samples"]]

    result = dict(index=row["index"], problem_id=row["problem_id"], horizon=row["horizon"], difficulty=row["difficulty"],
                  certified_openers=sum(certified.values()), certified_pushes=len(certified), runs={})
    env, xml, goal, _, initial, task, _ = initialize(problems, row, config, post_restore)
    pool = rank_first_pushes_h2(planner, env, goal, xml, initial, 1, restrict_obj=tuple(task["boundary_objects"]),
                                score=False, region_samples=row["target_samples"])
    keys = [(o, int(g.edge_idx), int(g.depth)) for o, g, _ in pool]
    if sorted(keys) != sorted(certified):
        result["error"] = f"pool has {len(keys)} pushes, certificate {len(certified)}, overlap {len(set(keys) & set(certified))}"
        return result
    result["runs"]["frozen"] = run_pushes(env, initial, pool, points)
    for variant in variants:
        try:
            env, _, _, _, initial, _, _ = initialize(problems, row, config, post_restore, variant[row["index"]])
        except ValueError as exc:
            result["runs"][variant[row["index"]]["variant"]] = dict(error=str(exc))
            continue
        result["runs"][variant[row["index"]]["variant"]] = run_pushes(env, initial, pool, points)
    return result


def unit(problems, row, variants, config, primitives, post_restore, destination):
    result = check(problems, row, variants, config, primitives, post_restore)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(destination)
    frozen = result["runs"].get("frozen") or []
    flips = {name: sum(a["opened"] != b["opened"] for a, b in zip(frozen, runs))
             for name, runs in result["runs"].items() if name != "frozen" and isinstance(runs, list)}
    return row["index"], result.get("error"), flips


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--variant", action="append", help="default: every variant in the manifest")
    parser.add_argument("--config", required=True)
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    by_variant = {}
    for line in (args.variants / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if args.variant is None or entry["variant"] in args.variant:
            by_variant.setdefault(entry["variant"], {})[entry["index"]] = dict(entry, root=str(args.variants))
    variants = [by_variant[name] for name in sorted(by_variant)]
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    indices = (args.only_index or [row["index"] for row in rows if row["horizon"] == 1])[args.shard::args.nshards]
    args.out.mkdir(parents=True, exist_ok=True)
    pending = [(rows[i], args.out / f"problem_{i:04d}.json") for i in indices
               if not (args.out / f"problem_{i:04d}.json").exists()]
    print(json.dumps(dict(event="start", problems=len(indices), pending=len(pending), variants=sorted(by_variant))), flush=True)
    context = multiprocessing.get_context("fork")
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))), mp_context=context) as pool:
        futures = [pool.submit(unit, args.problems, row, variants, args.config, args.primitives, post_restore, destination)
                   for row, destination in pending]
        for future in as_completed(futures):
            try:
                index, error, flips = future.result()
                print(json.dumps(dict(event="saved", index=index, error=error, flips=flips)), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
