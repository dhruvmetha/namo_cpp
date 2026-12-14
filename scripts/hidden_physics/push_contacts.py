#!/usr/bin/env python3
"""How often does a pushed block touch another block or a wall? Decides whether block-block and block-wall friction
need their own hidden-physics families.

Every candidate first push of each one-push problem (the pool flip_check.py runs, frozen scene only) runs once from the
certified start. The push controller (namo_push_controller.cpp) flags, during the push, the pushed object touching a
wall (wall_collision) or another movable (movable_collisions); a robot touching either aborts the push with a
failure_reason instead. So on a push without a failure, the flags are contacts of the pushed block.

Usage:
  python scripts/hidden_physics/push_contacts.py --problems <input/one_keyhole> --config <namo_config.yaml> \
      --post-restore-ids ids.json --out <dir> [--only-index 3 ...] [--shard 0 --nshards 3] [--workers 32]
  python scripts/hidden_physics/push_contacts.py --summarize <dir>
Writes <out>/problem_NNNN.json per problem.
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python",
             REPO / "scripts/hidden_physics"):
    sys.path.insert(0, str(path))


def contacts(problems, row, config, primitives, post_restore):
    from run_one_keyhole_frozen import initialize
    from eval_m3 import goal_open_pts
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    planner, _, _ = sandbox._make_planner("uniform", "", 3)
    planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
    points = [p[:2] for p in row["target_samples"]]
    env, xml, goal, _, initial, task, _ = initialize(problems, row, config, post_restore)
    pool = rank_first_pushes_h2(planner, env, goal, xml, initial, 1, restrict_obj=tuple(task["boundary_objects"]),
                                score=False, region_samples=row["target_samples"])
    pushes = []
    env.set_full_state(initial)
    start = env.get_observation()
    for obj, g, _ in pool:
        env.set_full_state(initial)
        info = env.step(make_action(obj, g)).info or {}
        end = env.get_observation()
        (x0, y0), (x1, y1) = start[f"{obj}_pose"][:2], end[f"{obj}_pose"][:2]
        pushes.append(dict(action=[obj, int(g.edge_idx), int(g.depth)], opened=bool(goal_open_pts(env, points)),
                           travel_mm=1000 * ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5,
                           failure=str(info.get("failure_reason", "")), wall=info.get("wall_collision") == "true",
                           movables=[m for m in str(info.get("movable_collisions", "")).split(",") if m],
                           stopped_early=info.get("stopped_early") == "true"))
    return dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], pushes=pushes)


def unit(problems, row, config, primitives, post_restore, destination):
    result = contacts(problems, row, config, primitives, post_restore)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(result) + "\n")
    temporary.replace(destination)
    return row["index"]


def summarize(out):
    results = [json.loads(p.read_text()) for p in sorted(out.glob("problem_*.json"))]
    print(f"{len(results)} problems, {sum(len(r['pushes']) for r in results)} first pushes")
    print("share of pushes that ran (no failure) where the pushed block touched: another block / a wall / either; "
          "then the same among openers")
    for tier in ("easy", "medium", "hard", "all"):
        rs = [r for r in results if tier == "all" or r["difficulty"] == tier]
        ran = [p for r in rs for p in r["pushes"] if not p["failure"]]
        openers = [p for p in ran if p["opened"]]

        def shares(ps):
            n = max(1, len(ps))
            block, wall = sum(bool(p["movables"]) for p in ps), sum(p["wall"] for p in ps)
            either = sum(bool(p["movables"]) or p["wall"] for p in ps)
            return f"{block / n:6.1%} {wall / n:6.1%} {either / n:6.1%} (n={len(ps)})"

        problems_touch = sum(any(p["opened"] and (p["movables"] or p["wall"]) for p in r["pushes"]) for r in rs)
        problems_only = sum(any(p["opened"] for p in r["pushes"]) and all(p["movables"] or p["wall"] for p in r["pushes"]
                                                                            if p["opened"] and not p["failure"]) for r in rs)
        print(f"  {tier:6s} ran {shares(ran)} | openers {shares(openers)} | problems with a touching opener "
              f"{problems_touch}/{len(rs)}, every opener touches {problems_only}/{len(rs)}")
    print("\nby depth, pushes that ran: median block travel (mm), and shares that stopped early (stuck abort, motion kept), "
          "touched a wall, touched a block; median travel of pushes that touched nothing and did not stop early")
    import statistics
    for tier in ("easy", "medium", "hard", "all"):
        for depth in range(5):
            ps = [p for r in results if tier == "all" or r["difficulty"] == tier for p in r["pushes"]
                  if not p["failure"] and p["action"][2] == depth]
            if not ps:
                continue
            free = [p["travel_mm"] for p in ps if not (p["wall"] or p["movables"] or p["stopped_early"])]
            print(f"  {tier:6s} depth {depth}: n={len(ps):5d} travel {statistics.median(p['travel_mm'] for p in ps):6.1f}  "
                  f"stopped early {sum(p['stopped_early'] for p in ps) / len(ps):6.1%}  wall {sum(p['wall'] for p in ps) / len(ps):6.1%}  "
                  f"block {sum(bool(p['movables']) for p in ps) / len(ps):6.1%}  free travel "
                  f"{statistics.median(free) if free else float('nan'):6.1f} (n={len(free)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
        return
    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    indices = (args.only_index or [row["index"] for row in rows if row["horizon"] == 1])[args.shard::args.nshards]
    args.out.mkdir(parents=True, exist_ok=True)
    pending = [(rows[i], args.out / f"problem_{i:04d}.json") for i in indices if not (args.out / f"problem_{i:04d}.json").exists()]
    print(json.dumps(dict(event="start", problems=len(indices), pending=len(pending))), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(unit, args.problems, row, args.config, args.primitives, post_restore, destination)
                   for row, destination in pending]
        for future in as_completed(futures):
            try:
                print(json.dumps(dict(event="saved", index=future.result())), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
