#!/usr/bin/env python3
"""Closed-loop identify-then-plan and the nominal-belief planner, up to 10 pushes, on one family of set v2.

Unknown-physics study (card EXP-2026-12-14). The candidate worlds are one family's door-object levels (mass: dm010
dm020 dm030 dm050 dm100 dm500). Each level in turn is the true world. Two arms run this same code and differ only
in the belief, the worlds the planner thinks it may be in:
- identify: starts with every level; after each executed push keeps the levels whose prediction of that push matches
  the observed pushed block and car pose within 1 mm and 0.5 degrees (none match: keeps the closest, logged);
- nominal: the control level only (--nominal), never updated.
Each step starts from the true state. The pool is every push of the door objects at that state (rank_first_pushes_h2
restricted to the boundary objects, as in flip_check.py), minus the tabu list. For a push a and believed world c, a
solves c in one if it opens in c; it solves c within two if it opens or, from where a leaves the blocks in c, some
push of that state's pool opens in c. A push that fails in c (failure_reason set) or moves nothing solves nothing.
--order n2 (default) executes the push solving the most believed worlds within two, ties to most solved in one, then
pool order. --order n1 ranks by solved in one first and looks two ahead only when no push opens in any believed world.
Ends: opened; gave_up (no push solves any believed world within two); pool_empty; budget (10 executed pushes). A push
that fails or moves nothing in the true world goes on a tabu list until the state changes; it still costs a push.
A push opens at 20% of the target points (goal_open_pts), as everywhere in this study. No learning.

--truth runs other true worlds against the same candidates, e.g. the whole-scene worlds wm00-wm09 against the door-mass
levels: there the truth is outside the candidate set, so identification can only find the closest level.

Usage:
  python scripts/hidden_physics/closed_loop.py --problems <input/one_keyhole> --variants <keyhole600_variants_v2> \
      --world dm010 --world dm020 ... --nominal dm010 --tier hard ... --config <yaml> --post-restore-ids ids.json \
      --out <dir> [--order n2] [--budget 10] [--only-index 203 ...] [--shard 0 --nshards 4] [--workers 32]
  Problems run one at a time, each in a fresh process with --workers helper processes for its simulations.
  python scripts/hidden_physics/closed_loop.py --summarize <dir> [--oracle <file: {"index|world": true/false}>]
Writes <out>/problem_NNNN.json.
"""

import argparse
import json
import math
import multiprocessing
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python",
             REPO / "scripts/hidden_physics"):
    sys.path.insert(0, str(path))

TOL_MM, TOL_DEG, STILL = 1.0, 0.5, 1e-6


def close(p, q, mm=TOL_MM, deg=TOL_DEG):
    turn = abs(math.degrees(math.atan2(math.sin(p[2] - q[2]), math.cos(p[2] - q[2]))))
    return 1000 * math.hypot(p[0] - q[0], p[1] - q[1]) <= mm and turn <= deg


def poses(env):
    return {k[:-5]: [float(v) for v in vals[:3]] for k, vals in env.get_observation().items() if k.endswith("_pose")}


def still(before, after):
    return all(max(abs(a - b) for a, b in zip(before[k], after[k])) <= STILL for k in before)


def pkey(push):
    return push[0], int(push[1].edge_idx), int(push[1].depth)


def flat(state):
    return list(state.qpos), list(state.qvel)


def unflat(qpos, qvel):
    import namo_rl
    state = namo_rl.RLState()
    state.qpos, state.qvel = qpos, qvel
    return state


class World:
    """Simulated pushes in the candidate worlds, cached by (world, state, push); counts what each arm asks for.

    With `procs` (a pool of processes that each hold their own copy of the candidate worlds), batches of one-push
    simulations and the two-push checks run in parallel; the parent keeps the one-push results in its cache."""

    def __init__(self, envs, planner, goal, xml, doors, row, procs=None, width=1):
        from eval_m3 import goal_open_pts
        self.envs, self.planner, self.goal, self.xml, self.doors, self.row = envs, planner, goal, xml, doors, row
        self.points = [p[:2] for p in row["target_samples"]]
        self.goal_open_pts = goal_open_pts
        self.procs, self.width = procs, width
        self.cache, self.pools, self.computed, self.asked = {}, {}, 0, 0

    @staticmethod
    def key(state):
        return np.asarray(state.qpos).tobytes()

    def pool(self, state):
        from namo.planners.opening.best_first_search import rank_first_pushes_h2
        k = self.key(state)
        if k not in self.pools:
            env = next(iter(self.envs.values()))   # the pool is geometry only: no physics step
            self.pools[k] = [(o, g) for o, g, _ in rank_first_pushes_h2(
                self.planner, env, self.goal, self.xml, state, 1, restrict_obj=self.doors, score=False,
                region_samples=self.row["target_samples"])]
        return self.pools[k]

    def find(self, state, key):
        return next(p for p in self.pool(state) if pkey(p) == key)

    def run(self, world, state, push):
        from namo.planners.opening.best_first_search import make_action
        env = self.envs[world]
        env.set_full_state(state)
        before = poses(env)
        info = env.step(make_action(*push)).info or {}
        after = poses(env)
        failure = str(info.get("failure_reason", ""))
        self.computed += 1
        return dict(opened=bool(self.goal_open_pts(env, self.points)), failure=failure,
                    dead=bool(failure) or still(before, after), poses=after, state=env.get_full_state())

    def push(self, world, state, push):
        self.asked += 1
        k = (world, self.key(state), *pkey(push))
        if k not in self.cache:
            self.cache[k] = self.run(world, state, push)
        return self.cache[k]

    def batch(self, items):
        """One-push outcomes for (world, state, push) items, computed in parallel where not cached."""
        keys = [(w, self.key(st), *pkey(p)) for w, st, p in items]
        todo = list({k: item for k, item in zip(keys, items) if k not in self.cache}.items())
        self.asked += len(items)
        if self.procs and len(todo) > 1:
            results = self.procs.map(child_push, [(w, flat(st), pkey(p)) for _, (w, st, p) in todo],
                                     chunksize=max(1, len(todo) // (4 * self.width)))
            for (k, _), r in zip(todo, results):
                self.computed += r.pop("computed")
                self.cache[k] = dict(r, state=unflat(*r["state"]))
        else:
            for k, (w, st, p) in todo:
                self.cache[k] = self.run(w, st, p)
        return [self.cache[k] for k in keys]

    def opener(self, world, state):
        return any(self.push(world, state, p)["opened"] for p in self.pool(state))

    def within_two(self, tasks):
        """For (solved so far, [(world, state after the first push)], bound): worlds solved within two pushes,
        stopping early once the count cannot exceed the bound (then the returned count is at most the bound)."""
        if self.procs and len(tasks) > 1:
            results = self.procs.map(child_within_two, [(n, [(w, flat(st)) for w, st in live], b)
                                                        for n, live, b in tasks], chunksize=1)
            self.computed += sum(c for _, c in results)
            return [n for n, _ in results]
        return [count_within_two(self, n, live, b) for n, live, b in tasks]


def count_within_two(sim, solved, live, bound):
    left = len(live)
    for world, state in live:
        if solved + left <= bound:
            break
        left -= 1
        solved += sim.opener(world, state)
    return solved


CHILD = None


def child_init(args):
    global CHILD
    CHILD = build(*args)[0]


def child_push(task):
    world, state, key = task
    state = unflat(*state)
    before = CHILD.computed
    out = CHILD.run(world, state, CHILD.find(state, key))
    return dict(out, state=flat(out["state"]), computed=CHILD.computed - before)


def child_within_two(task):
    solved, live, bound = task
    before = CHILD.computed
    solved = count_within_two(CHILD, solved, [(w, unflat(*st)) for w, st in live], bound)
    return solved, CHILD.computed - before


def plan(sim, state, belief, tabu, order):
    pool = [p for p in sim.pool(state) if (p[0], int(p[1].edge_idx), int(p[1].depth)) not in tabu]
    if not pool:
        return None, "pool_empty", {}
    if len(belief) == 1:   # one world: the first opener in pool order wins outright
        for j, p in enumerate(pool):
            if sim.push(belief[0], state, p)["opened"]:
                return p, None, dict(n1=1, n2=1)
    flat_one = sim.batch([(c, state, p) for c in belief for p in pool])
    one = {c: flat_one[i * len(pool):(i + 1) * len(pool)] for i, c in enumerate(belief)}
    n1 = [sum(one[c][j]["opened"] for c in belief) for j in range(len(pool))]
    top = max(range(len(pool)), key=lambda j: (n1[j], -j))
    if n1[top] == len(belief) or (order == "n1" and n1[top] > 0):
        return pool[top], None, dict(n1=n1[top], n2=n1[top])
    best, best_n2 = (top, n1[top]) if n1[top] > 0 else (None, 0)
    ranked = sorted(range(len(pool)), key=lambda j: (-n1[j], j))
    chunk = 4 * sim.width if sim.procs else 1
    for at in range(0, len(ranked), chunk):   # in rank order; the bound is the best so far, so the pick equals a serial pass
        tasks, idx = [], []
        for j in ranked[at:at + chunk]:
            live = [(c, one[c][j]["state"]) for c in belief if not one[c][j]["opened"] and not one[c][j]["dead"]]
            if n1[j] + len(live) > best_n2:
                tasks.append((n1[j], live, best_n2))
                idx.append(j)
        for j, solved in zip(idx, sim.within_two(tasks)):
            if solved > best_n2:
                best, best_n2 = j, solved
        if best_n2 == len(belief):
            break
    if best is None:
        return None, "gave_up", {}
    return pool[best], None, dict(n1=n1[best], n2=best_n2)


def episode(sim, start, truth, belief, budget, order, identify):
    state, tabu, steps, pin = start, set(), [], None
    door0 = {d: poses_of(sim, truth, start)[d] for d in sim.doors}
    end = "budget"
    for t in range(1, budget + 1):
        asked = sim.asked
        push, why, score = plan(sim, state, belief, tabu, order)
        if push is None:
            end = why
            break
        key = (push[0], int(push[1].edge_idx), int(push[1].depth))
        real = sim.run(truth, state, push)
        sim.computed -= 1   # the true world's push is the arm's executed push, not a planning simulation
        step = dict(action=list(key), belief=list(belief), opened=real["opened"], failure=real["failure"],
                    dead=real["dead"], asked=sim.asked - asked, **score)
        if identify:
            predicted = dict(zip(belief, sim.batch([(c, state, push) for c in belief])))
            keep = [c for c in belief if close(predicted[c]["poses"][push[0]], real["poses"][push[0]])
                    and close(predicted[c]["poses"]["robot"], real["poses"]["robot"])]
            if not keep:
                error = lambda c: max(1000 * math.dist(predicted[c]["poses"][n][:2], real["poses"][n][:2])
                                      for n in (push[0], "robot"))
                keep = [min(belief, key=error)]
                step["belief_fallback"] = True
            belief = keep
            if pin is None and belief == [truth]:
                pin = t
        steps.append(step)
        if still(poses_of(sim, truth, state), real["poses"]):
            tabu.add(key)
        else:
            tabu = set()
        state = real["state"]
        if real["opened"]:
            end = "opened"
            break
    final = poses_of(sim, truth, state)
    return dict(end=end, pushes=len(steps), solved=end == "opened", belief_end=list(belief), pin=pin,
                door_moved=any(not close(door0[d], final[d]) for d in sim.doors), steps=steps)


def poses_of(sim, world, state):
    env = sim.envs[world]
    env.set_full_state(state)
    return poses(env)


def build(problems, row, worlds, config, primitives, post_restore, variants):
    from run_one_keyhole_frozen import initialize
    from namo.strategies import PrimitiveGoalStrategy
    import eval_bestfirst as sandbox

    sandbox.CFG, sandbox.DATA_DIR = config, primitives
    planner, _, _ = sandbox._make_planner("uniform", "", 3)
    planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
    envs, start = {}, None
    for w in worlds:
        env, xml, goal, _, initial, task, _ = initialize(problems, row, config, post_restore, variants[w])
        envs[w], start = env, initial
    return World(envs, planner, goal, xml, tuple(task["boundary_objects"]), row), start


def unit(problems, row, worlds, truths, nominal, variants, config, primitives, post_restore, budget, order, width,
         destination):
    began = time.time()
    procs = None
    if width > 1:   # fork the helpers before this process builds any environment
        procs = multiprocessing.get_context("fork").Pool(
            width, initializer=child_init, initargs=((problems, row, worlds, config, primitives, post_restore, variants),))
    sim, start = build(problems, row, list(dict.fromkeys(worlds + truths)), config, primitives, post_restore, variants)
    sim.procs, sim.width = procs, width
    out = dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], horizon=row["horizon"],
               worlds=list(worlds), truths=list(truths), nominal=nominal, order=order, budget=budget, pool0=len(sim.pool(start)), runs={})
    for truth in truths:
        for arm in ("identify", "nominal"):
            computed, asked, t0 = sim.computed, sim.asked, time.time()
            belief = list(worlds) if arm == "identify" else [nominal]
            run = episode(sim, start, truth, belief, budget, order, arm == "identify")
            run.update(computed=sim.computed - computed, asked=sim.asked - asked, seconds=round(time.time() - t0, 1))
            out["runs"][f"{arm}|{truth}"] = run
    out.update(computed=sim.computed, seconds=round(time.time() - began, 1), width=width)
    if procs:
        procs.close()
        procs.join()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(out) + "\n")
    temporary.replace(destination)


def summarize(out, oracle_path):
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("problem_*.json"))]
    oracle = json.loads(Path(oracle_path).read_text()) if oracle_path else None
    budget = rows[0]["budget"]
    print(f"{len(rows)} problems, order {rows[0]['order']}, budget {budget}. success = opened within the budget; "
          f"mean pushes counts unsolved runs at {budget}; median over solved; within k = solved within k pushes")
    for horizon, tier in [(h, t) for h in (1, 2) for t in ("easy", "medium", "hard")]:
        for truth in rows[0]["truths"]:
            for arm in ("identify", "nominal"):
                rs = [r["runs"][f"{arm}|{truth}"] for r in rows if (r["horizon"], r["difficulty"]) == (horizon, tier)]
                if not rs:
                    continue
                n = len(rs)
                solved = [x["pushes"] for x in rs if x["solved"]]
                within = [sum(x["solved"] and x["pushes"] <= k for x in rs) for k in range(1, budget + 1)]
                ends = {e: sum(x["end"] == e for x in rs) for e in ("gave_up", "budget", "pool_empty")}
                spent = statistics.mean(x["pushes"] for x in rs)
                line = (f"  {horizon}push {tier:6s} {truth} {arm:8s} n={n:3d} success {100 * len(solved) / n:5.1f}%  mean "
                        f"{statistics.mean(x['pushes'] if x['solved'] else budget for x in rs):4.2f}  median "
                        f"{statistics.median(solved) if solved else float('nan'):3.1f}  spent {spent:4.2f}  gave up "
                        f"{ends['gave_up']:3d} budget {ends['budget']:3d} empty {ends['pool_empty']:3d}  within k "
                        + " ".join(str(w) for w in within))
                if arm == "identify":
                    pins = [x["pin"] for x in rs if x["pin"]]
                    line += f"  | pinned {len(pins)}/{n}, after push {statistics.median(pins) if pins else '-'}"
                if oracle:
                    gave = [r for r in rows if (r["horizon"], r["difficulty"]) == (horizon, tier)
                            and r["runs"][f"{arm}|{truth}"]["end"] == "gave_up"]
                    solvable = sum(oracle.get(f"{r['index']}|{truth}", False) for r in gave)
                    line += f"  | gave up on oracle-solvable {solvable}/{len(gave)}"
                print(line)
    print("cost: simulated pushes computed per problem (all worlds and both arms, shared cache), seconds per problem")
    for horizon, tier in [(h, t) for h in (1, 2) for t in ("easy", "medium", "hard")]:
        rs = [r for r in rows if (r["horizon"], r["difficulty"]) == (horizon, tier)]
        if rs:
            print(f"  {horizon}push {tier:6s} n={len(rs)} pushes median {statistics.median(r['computed'] for r in rs):.0f} max "
                  f"{max(r['computed'] for r in rs)}  seconds median {statistics.median(r['seconds'] for r in rs):.0f} "
                  f"max {max(r['seconds'] for r in rs):.0f}  pool median {statistics.median(r['pool0'] for r in rs):.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", type=Path)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--world", action="append")
    parser.add_argument("--nominal")
    parser.add_argument("--truth", action="append", help="true worlds (default: the candidate worlds); a whole-scene "
                        "world here is outside the candidate set, so the identify arm's model is wrong by design")
    parser.add_argument("--tier", action="append")
    parser.add_argument("--horizon", type=int, action="append", help="1 and/or 2 (default both: all 600 problems)")
    parser.add_argument("--config")
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--order", choices=("n2", "n1"), default="n2")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--oracle")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize, args.oracle)
        return
    assert args.nominal in args.world
    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    variants = {}
    for line in (args.variants / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry["variant"] in args.world + (args.truth or []):
            variants.setdefault(entry["index"], {})[entry["variant"]] = dict(entry, root=str(args.variants))
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    units = [r["index"] for r in rows if r["horizon"] in (args.horizon or (1, 2)) and r["difficulty"] in args.tier
             and (not args.only_index or r["index"] in args.only_index)]
    random.Random(20261214).shuffle(units)
    units = units[args.shard::args.nshards]
    destination = lambda i: args.out / f"problem_{i:04d}.json"
    pending = [i for i in units if not destination(i).exists()]
    print(json.dumps(dict(event="start", units=len(units), pending=len(pending))), flush=True)
    failures = 0
    for i in pending:   # each problem in a fresh process, which forks its own helpers
        began = time.time()
        proc = multiprocessing.get_context("fork").Process(target=unit, args=(
            args.problems, rows[i], args.world, args.truth or args.world, args.nominal, variants[i], args.config,
            args.primitives, post_restore, args.budget, args.order, args.workers, destination(i)))
        proc.start()
        proc.join()
        if proc.exitcode == 0 and destination(i).exists():
            print(json.dumps(dict(event="saved", index=i, seconds=round(time.time() - began, 1))), flush=True)
        else:
            failures += 1
            print(json.dumps(dict(event="failed", index=i, exitcode=proc.exitcode)), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
