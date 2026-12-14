#!/usr/bin/env python3
"""Identify-then-plan against blind second pushes, up to two pushes, on a family of hidden-physics worlds.

Unknown-physics study. The candidate worlds are one family's levels (for example bm005, bm010, bm020, bm030, bm050,
the door object's mass). Each level in turn is the true world. Every arm makes the same first push: the one that opens
in the most candidate worlds (ties: one that opens in the frozen scene, then pool order), read from flip_check.py's results, which hold every first push in
every world. If it opens in the true world the problem takes one push. If not, from where it left the blocks in the
true world:
- identify: keep the candidate worlds whose outcome of that push (pushed block and car pose, from flip_check) matches the
  true world's within 1 mm and 0.5 degrees; simulate every push of the pool from the observed state in each of them;
  push the one that opens in the most (ties by pool order);
- repeat: the same push again;
- same contact: the same object and edge, at the depth that opens in the most consistent worlds;
- best: any second push that opens in the true world (the oracle given this first push).
A push opens at 20% of the target points (goal_open_pts), as in flip_check.py. No learning anywhere.

Usage:
  python scripts/hidden_physics/identify_plan.py --problems <input/one_keyhole> --variants <dir> --flip <flip results> \
      --world bm005 --world bm010 ... --tier hard ... --config <yaml> --post-restore-ids ids.json --out <dir> \
      [--only-index 203 ...] [--shard 0 --nshards 4] [--workers 32]
  python scripts/hidden_physics/identify_plan.py --summarize <dir>
Writes <out>/problem_NNNN.json.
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

TOL_MM, TOL_DEG = 1.0, 0.5


def close(p, q):
    turn = abs(math.degrees(math.atan2(math.sin(p[2] - q[2]), math.cos(p[2] - q[2]))))
    return 1000 * math.hypot(p[0] - q[0], p[1] - q[1]) <= TOL_MM and turn <= TOL_DEG


def unit(problems, row, flip, worlds, variants, config, primitives, post_restore, destination):
    from run_one_keyhole_frozen import initialize
    from eval_m3 import goal_open_pts
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    planner, _, _ = sandbox._make_planner("uniform", "", 3)
    planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
    points = [p[:2] for p in row["target_samples"]]
    runs = flip["runs"]
    n = len(runs["frozen"])
    votes = [sum(runs[w][i]["opened"] for w in worlds) for i in range(n)]
    first = max(range(n), key=lambda i: (votes[i], runs["frozen"][i]["opened"], -i))
    key = tuple(runs["frozen"][first]["action"])
    envs = {w: initialize(problems, row, config, post_restore, variants[w]) for w in worlds}
    out = dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], first=list(key),
               first_votes=votes[first], worlds=list(worlds), truths={}, calls=0)
    for truth in worlds:
        record = dict(opened1=runs[truth][first]["opened"],
                      consistent=[c for c in worlds if close(runs[c][first]["pose"], runs[truth][first]["pose"])
                                  and close(runs[c][first]["robot"], runs[truth][first]["robot"])])
        out["truths"][truth] = record
        if record["opened1"]:
            continue
        env, xml, goal, _, start, task, _ = envs[truth]
        doors = tuple(task["boundary_objects"])
        pool0 = {(o, int(g.edge_idx), int(g.depth)): g for o, g, _ in
                 rank_first_pushes_h2(planner, env, goal, xml, start, 1, restrict_obj=doors, score=False,
                                      region_samples=row["target_samples"])}
        env.set_full_state(start)
        env.step(make_action(key[0], pool0[key]))
        out["calls"] += 1
        observed = env.get_observation()
        record["replay_matches_flip"] = close(list(observed[f"{key[0]}_pose"][:3]), runs[truth][first]["pose"])
        s1 = env.get_full_state()
        pool = rank_first_pushes_h2(planner, env, goal, xml, s1, 1, restrict_obj=doors, score=False,
                                    region_samples=row["target_samples"])
        opens = {}
        for c in record["consistent"]:
            env_c = envs[c][0]
            opens[c] = []
            for o, g, _ in pool:
                env_c.set_full_state(s1)
                env_c.step(make_action(o, g))
                out["calls"] += 1
                opens[c].append(bool(goal_open_pts(env_c, points)))
        keys = [(o, int(g.edge_idx), int(g.depth)) for o, g, _ in pool]
        score = [sum(opens[c][j] for c in record["consistent"]) for j in range(len(pool))]
        truth_opens = opens.get(truth)
        if truth_opens is None:    # the true world fell outside its own tolerance (simulator jitter): measure it too
            truth_opens = []
            for o, g, _ in pool:
                env.set_full_state(s1)
                env.step(make_action(o, g))
                out["calls"] += 1
                truth_opens.append(bool(goal_open_pts(env, points)))
        pick = max(range(len(pool)), key=lambda j: (score[j], -j)) if pool else None
        same = [j for j, k in enumerate(keys) if k[0] == key[0] and k[1] == key[1]]
        pick_same = max(same, key=lambda j: (score[j], -j)) if same else None
        repeat = keys.index(key) if key in keys else None
        record.update(pool2=len(pool), identify=list(keys[pick]) if pick is not None else None,
                      identify_opened=bool(pick is not None and truth_opens[pick]),
                      repeat_opened=bool(repeat is not None and truth_opens[repeat]),
                      same_contact_opened=bool(pick_same is not None and truth_opens[pick_same]),
                      best_opened=any(truth_opens), true_openers2=sum(truth_opens))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(out) + "\n")
    temporary.replace(destination)
    return row["index"], out["calls"]


def summarize(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("problem_*.json"))]
    worlds = rows[0]["worlds"]
    print("same first push for every arm (opens in the most candidate worlds). Solved within 1 push / within 2 pushes, "
          "by arm; pinned = the true level is the only consistent one after the first push (problems not solved by it)")
    for tier in ("easy", "medium", "hard"):
        for truth in worlds:
            rs = [r["truths"][truth] for r in rows if r["difficulty"] == tier]
            if not rs:
                continue
            one = sum(t["opened1"] for t in rs)
            rest = [t for t in rs if not t["opened1"]]
            two = {arm: one + sum(t[f"{arm}_opened"] for t in rest) for arm in ("repeat", "same_contact", "identify", "best")}
            pinned = sum(len(t["consistent"]) == 1 for t in rest)
            print(f"  {tier:6s} {truth}: n={len(rs):3d}  1 push {one:3d}  within 2: repeat {two['repeat']:3d}  same contact "
                  f"{two['same_contact']:3d}  identify {two['identify']:3d}  best {two['best']:3d}  | pinned {pinned}/{len(rest)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=Path)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--flip", type=Path)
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
            variants.setdefault(entry["index"], {})[entry["variant"]] = dict(entry, root=str(args.variants))
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    units = []
    for path in sorted(args.flip.glob("problem_*.json")):
        flip = json.loads(path.read_text())
        if (args.only_index and flip["index"] not in args.only_index) or flip["difficulty"] not in args.tier:
            continue
        if all(isinstance(flip["runs"].get(w), list) for w in args.world):
            units.append(flip["index"])
    random.Random(20261214).shuffle(units)
    units = units[args.shard::args.nshards]
    destination = lambda i: args.out / f"problem_{i:04d}.json"
    pending = [i for i in units if not destination(i).exists()]
    print(json.dumps(dict(event="start", units=len(units), pending=len(pending))), flush=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(unit, args.problems, rows[i], json.loads((args.flip / f"problem_{i:04d}.json").read_text()),
                               args.world, variants[i], args.config, args.primitives, post_restore, destination(i))
                   for i in pending]
        for future in as_completed(futures):
            try:
                index, calls = future.result()
                print(json.dumps(dict(event="saved", index=index, calls=calls)), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
