#!/usr/bin/env python3
"""When a heavy world loses every one-push opener, does a second push recover it, and does it have to be clever?

Unknown-physics study, second-push slice. For each one-push problem and world where flip_check.py found no first push
that opens (a "lost" problem), every nominal opener (a push that opens in the frozen scene) runs from the world's
certified start, and from where it leaves the blocks:
- the same object and edge again at each depth 0-4 (re-push at the same contact; depth equal to the first push's is
  "repeat the push"). Edge points come 15 per face, interleaved (namo_push_controller.cpp generate_rectangular_edge_points:
  indices below 30 alternate top/bottom, from 30 on right/left), so "same face" is the same object, same side group;
- every push in the candidate pool at that state (rank_first_pushes_h2 without scores, frozen door objects), the
  best any second push can do after a nominal opener.
A push opens at 20% of the target points (goal_open_pts), as in flip_check.py.

Usage:
  python scripts/hidden_physics/second_push.py --problems <input/one_keyhole> --variants <v1 dir> --flip <flip results dir> \
      --world bm020 --world bm030 ... --tier hard --tier medium --config <yaml> --post-restore-ids ids.json --out <dir> \
      [--only-index 203 ...] [--shard 0 --nshards 4] [--workers 32]
  python scripts/hidden_physics/second_push.py --summarize <dir>
Writes <out>/<world>/problem_NNNN.json.
"""

import argparse
import json
import math
import multiprocessing
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python",
             REPO / "scripts/hidden_physics"):
    sys.path.insert(0, str(path))


def unit(problems, row, variant, openers, config, primitives, post_restore, destination):
    from run_one_keyhole_frozen import initialize
    from eval_m3 import goal_open_pts
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    planner, _, _ = sandbox._make_planner("uniform", "", 3)
    planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
    points = [p[:2] for p in row["target_samples"]]
    env, xml, goal, _, start, task, _ = initialize(problems, row, config, post_restore, variant)
    doors = tuple(task["boundary_objects"])
    first_pool = rank_first_pushes_h2(planner, env, goal, xml, start, 1, restrict_obj=doors, score=False,
                                      region_samples=row["target_samples"])
    by_key = {(o, int(g.edge_idx), int(g.depth)): g for o, g, _ in first_pool}

    def push(state, obj, goal_):
        env.set_full_state(state)
        before = env.get_observation()
        info = env.step(make_action(obj, goal_)).info or {}
        after = env.get_observation()
        (x0, y0), (x1, y1) = before[f"{obj}_pose"][:2], after[f"{obj}_pose"][:2]
        return dict(opened=bool(goal_open_pts(env, points)), failure=str(info.get("failure_reason", "")),
                    travel_mm=1000 * math.hypot(x1 - x0, y1 - y0))

    firsts, calls = [], 0
    for key in openers:
        obj, edge, depth = key
        record = dict(action=list(key), **push(start, obj, by_key[key]))
        calls += 1
        s1 = env.get_full_state()
        second_pool = rank_first_pushes_h2(planner, env, goal, xml, s1, 1, restrict_obj=doors, score=False,
                                           region_samples=row["target_samples"])
        same, others = {}, []
        for o, g, _ in second_pool:
            result = push(s1, o, g)
            calls += 1
            if o == obj and int(g.edge_idx) == edge:
                same[int(g.depth)] = result
            if result["opened"]:
                others.append([o, int(g.edge_idx), int(g.depth)])
        record.update(same_contact={str(d): same[d]["opened"] for d in sorted(same)},
                      same_contact_reachable=edge in {int(g.edge_idx) for o, g, _ in second_pool if o == obj},
                      second_openers=others, second_pool=len(second_pool))
        firsts.append(record)
    out = dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], world=variant["variant"],
               calls=calls, first_pushes=firsts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(out) + "\n")
    temporary.replace(destination)
    return row["index"], variant["variant"], calls


def face(edge):
    """Which side of the block an edge index sits on: top, bottom, right, left."""
    return ("top", "bottom")[edge % 2] if edge < 30 else ("right", "left")[edge % 2]


def summarize(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*/problem_*.json"))]
    print("lost one-push problems (no first push opens in the world); recovered with a second push after a nominal opener:")
    print("  repeat = the same push again; same contact = same object and edge, any depth; same face = same object and side,"
          " any point and depth; any = any push in the pool")
    for world in sorted({r["world"] for r in rows}):
        for tier in ("easy", "medium", "hard"):
            rs = [r for r in rows if r["world"] == world and r["difficulty"] == tier]
            if not rs:
                continue
            repeat = sum(any(f["same_contact"].get(str(f["action"][2])) for f in r["first_pushes"]) for r in rs)
            same = sum(any(any(f["same_contact"].values()) for f in r["first_pushes"]) for r in rs)
            side = sum(any(o == f["action"][0] and face(e) == face(f["action"][1]) for f in r["first_pushes"]
                           for o, e, _ in f["second_openers"]) for r in rs)
            anyp = sum(any(f["second_openers"] for f in r["first_pushes"]) for r in rs)
            calls = sum(r["calls"] for r in rs)
            print(f"  {world} {tier:6s} lost {len(rs):3d}: repeat {repeat:3d} ({repeat / len(rs):5.1%})  same contact "
                  f"{same:3d} ({same / len(rs):5.1%})  same face {side:3d} ({side / len(rs):5.1%})  any {anyp:3d} ({anyp / len(rs):5.1%})  calls {calls}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=Path)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--flip", type=Path, help="flip_check.py results folder holding these worlds")
    parser.add_argument("--world", action="append")
    parser.add_argument("--tier", action="append")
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
    variants = {}
    for line in (args.variants / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["variant"] in args.world:
            variants[(entry["variant"], entry["index"])] = dict(entry, root=str(args.variants))
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    units = []
    for path in sorted(args.flip.glob("problem_*.json")):
        flip = json.loads(path.read_text())
        if (args.only_index and flip["index"] not in args.only_index) or flip["difficulty"] not in args.tier:
            continue
        frozen = flip["runs"]["frozen"]
        openers = [tuple(a["action"]) for a in frozen if a["opened"]]
        for world in args.world:
            run = flip["runs"].get(world)
            if isinstance(run, list) and openers and not any(a["opened"] for a in run):
                units.append((flip["index"], world, [list(o) for o in openers]))
    random.Random(20261214).shuffle(units)
    units = units[args.shard::args.nshards]
    destination = lambda i, w: args.out / w / f"problem_{i:04d}.json"
    pending = [u for u in units if not destination(u[0], u[1]).exists()]
    print(json.dumps(dict(event="start", units=len(units), pending=len(pending))), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(unit, args.problems, rows[i], variants[(w, i)], [tuple(o) for o in openers], args.config,
                               args.primitives, post_restore, destination(i, w)) for i, w, openers in pending]
        for future in as_completed(futures):
            try:
                index, world, calls = future.result()
                print(json.dumps(dict(event="saved", index=index, world=world, calls=calls)), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
