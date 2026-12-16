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

Deep arms (card EXP-2026-12-14, follow-up run 1): --arm identify_deep / nominal_deep with --deep 10. Each is its
two-push arm except where that arm gives up: it then runs deep_search, a beam search (width --deep) of up to the
pushes the budget has left, in each believed level, executes the shortest plan found while each push lands where
that level predicted, and plans again on a mismatch. --pairs limits a run to given (problem, arm, true world) pairs.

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
import os
import random
import socket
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
    simulations run in parallel and come back to the parent's cache. The search itself stays serial, so its
    choices are the same as without helpers."""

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
        # reach = target points the robot reaches; opened is eval_m3.goal_open_pts on the same count (20%, at least 1)
        reach = env.count_reachable_points(self.points)[0] if self.points else 0
        return dict(opened=bool(self.points) and reach >= max(1, math.ceil(0.2 * len(self.points))), reach=int(reach),
                    failure=failure, dead=bool(failure) or still(before, after), poses=after, state=env.get_full_state())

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

    def scan(self, world, state, pool):
        """Index of the first push of `pool` that opens in `world` from `state`, or None. With helpers, pushes
        run `width` at a time in pool order, so at most one round runs past the first opener."""
        step = self.width if self.procs else 1
        for at in range(0, len(pool), step):
            outs = self.batch([(world, state, p) for p in pool[at:at + step]])
            hit = next((at + j for j, o in enumerate(outs) if o["opened"]), None)
            if hit is not None:
                return hit
        return None

    def opener(self, world, state):
        return self.scan(world, state, self.pool(state)) is not None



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


def plan(sim, state, belief, tabu, order):
    pool = [p for p in sim.pool(state) if (p[0], int(p[1].edge_idx), int(p[1].depth)) not in tabu]
    if not pool:
        return None, "pool_empty", {}
    if len(belief) == 1:   # one world: the first opener in pool order wins outright
        hit = sim.scan(belief[0], state, pool)
        if hit is not None:
            return pool[hit], None, dict(n1=1, n2=1)
    flat_one = sim.batch([(c, state, p) for c in belief for p in pool])
    one = {c: flat_one[i * len(pool):(i + 1) * len(pool)] for i, c in enumerate(belief)}
    n1 = [sum(one[c][j]["opened"] for c in belief) for j in range(len(pool))]
    top = max(range(len(pool)), key=lambda j: (n1[j], -j))
    if n1[top] == len(belief) or (order == "n1" and n1[top] > 0):
        return pool[top], None, dict(n1=n1[top], n2=n1[top])
    best, best_n2 = (top, n1[top]) if n1[top] > 0 else (None, 0)
    for j in sorted(range(len(pool)), key=lambda j: (-n1[j], j)):
        live = [c for c in belief if not one[c][j]["opened"] and not one[c][j]["dead"]]
        solved, left = n1[j], len(live)
        if solved + left <= best_n2:
            continue
        for c in live:
            if solved + left <= best_n2:
                break
            left -= 1
            solved += sim.opener(c, one[c][j]["state"])
        if solved > best_n2:
            best, best_n2 = j, solved
        if best_n2 == len(belief):
            break
    if best is None:
        return None, "gave_up", {}
    return pool[best], None, dict(n1=n1[best], n2=best_n2)


def deep_search(sim, world, state, tabu, depth, beam):
    """Shortest plan of 3 to `depth` pushes that opens in `world` from `state`, or None (card EXP-2026-12-14, run 1).

    Layers 1 and 2 are complete (the two-push check has already simulated them, so they come from the cache). From
    layer 2 on, a beam of `beam` states, ranked by target points reached, then by door-object travel from `state`,
    then by generation order, is expanded with every push of its pool. Children that fail, or leave every door object
    within tolerance of their parent, are dropped, and so are states within tolerance of one already kept."""
    if depth < 3:
        return None
    root = poses_of(sim, world, state)
    doors = lambda ps: {d: ps[d] for d in sim.doors}
    moved = lambda ps, parent: any(not close(ps[d], parent[d]) for d in sim.doors)
    travel = lambda ps: sum(math.dist(ps[d][:2], root[d][:2]) for d in sim.doors)

    def children(frontier):   # frontier: [(plan, state, door poses)] -> one-push children, in generation order
        items, owners = [], []
        for plan_, st, ps in frontier:
            pool = sim.pool(st)
            if not plan_:
                pool = [p for p in pool if pkey(p) not in tabu]
            items += [(world, st, p) for p in pool]
            owners += [(plan_ + [p], ps) for p in pool]
        outs = sim.batch(items)
        return [(plan_, out) for (plan_, parent), out in zip(owners, outs)
                if not out["dead"] and moved(out["poses"], parent)]

    def keep(kids):
        ranked = sorted(range(len(kids)), key=lambda i: (-kids[i][1]["reach"], -travel(kids[i][1]["poses"]), i))
        kept = []
        for i in ranked:
            plan_, out = kids[i]
            ps = doors(out["poses"])
            if all(moved(ps, k[2]) for k in kept):
                kept.append((plan_, out["state"], ps))
            if len(kept) == beam:
                break
        return kept

    first = children([([], state, doors(root))])
    layer = children([(plan_, out["state"], doors(out["poses"])) for plan_, out in first])
    for _ in range(3, depth + 1):
        frontier = keep(layer)
        if not frontier:
            return None
        layer = children(frontier)
        hit = next((plan_ for plan_, out in layer if out["opened"]), None)
        if hit is not None:
            return hit
    return None


def episode(sim, start, truth, belief, budget, order, identify, beam=0, replay=None):
    """One closed-loop run. With `replay` (a recorded run of the same arm, problem and true world), the recorded
    pushes are executed first and the recorded beliefs taken as they are, so the run makes the recorded decisions
    up to where the recording stopped, whatever machine recorded it; planning starts there. A recorded push missing
    from this machine's pool at that state ends the replay early (the step after it says replay_lost)."""
    state, tabu, steps, pin = start, set(), [], None
    queue, level = [], None   # deep arms: the rest of a deep plan and the level it was made in
    door0 = {d: poses_of(sim, truth, start)[d] for d in sim.doors}
    end = "budget"
    for t in range(1, budget + 1):
        asked = sim.asked
        push, why, score = None, None, {}
        rec = replay["steps"][t - 1] if replay and t <= len(replay["steps"]) else None
        if rec is not None:
            push = next((p for p in sim.pool(state) if pkey(p) == tuple(rec["action"])), None)
            score = dict(replayed=True) if push is not None else dict(replay_lost=True)
            if push is None:
                replay = None
        if push is None and queue:
            key = pkey(queue[0])
            push = next((p for p in sim.pool(state) if pkey(p) == key and key not in tabu), None)
            queue = queue[1:] if push is not None else []
            if push is not None:
                score = dict(planned=True)
        if push is None:
            push, why, planned = plan(sim, state, belief, tabu, order)
            score = dict(score, **planned)
            if push is None and why == "gave_up" and beam:
                found = [(c, deep_search(sim, c, state, tabu, budget - len(steps), beam)) for c in belief]
                found = [(len(p), i, c, p) for i, (c, p) in enumerate(found) if p]
                if found:
                    _, _, level, deep = min(found)
                    push, queue, score = deep[0], deep[1:], dict(score, deep=len(deep), level=level)
        if push is None:
            end = why
            break
        key = (push[0], int(push[1].edge_idx), int(push[1].depth))
        real = sim.run(truth, state, push)
        sim.computed -= 1   # the true world's push is the arm's executed push, not a planning simulation
        step = dict(action=list(key), belief=list(belief), opened=real["opened"], failure=real["failure"],
                    dead=real["dead"], asked=sim.asked - asked, **score)
        if queue:   # keep the deep plan only while its level predicts what happened
            guess = sim.push(level, state, push)
            if not (close(guess["poses"][push[0]], real["poses"][push[0]])
                    and close(guess["poses"]["robot"], real["poses"]["robot"])):
                queue = []
        if score.get("replayed"):
            belief = list(replay["steps"][t]["belief"] if t < len(replay["steps"]) else replay["belief_end"])
            if rec.get("belief_fallback"):
                step["belief_fallback"] = True
            if replay["pin"] is not None and replay["pin"] <= t and pin is None:
                pin = replay["pin"]
        elif identify:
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
            if level not in belief:
                queue = []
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
         destination, arms=("identify", "nominal"), beam=0, pairs=None, replay_from=None):
    began = time.time()
    procs = None
    if width > 1:   # fork the helpers before this process builds any environment
        procs = multiprocessing.get_context("fork").Pool(
            width, initializer=child_init, initargs=((problems, row, worlds, config, primitives, post_restore, variants),))
    sim, start = build(problems, row, list(dict.fromkeys(worlds + truths)), config, primitives, post_restore, variants)
    sim.procs, sim.width = procs, width
    out = dict(index=row["index"], problem_id=row["problem_id"], difficulty=row["difficulty"], horizon=row["horizon"],
               worlds=list(worlds), truths=list(truths), nominal=nominal, order=order, budget=budget, pool0=len(sim.pool(start)), runs={})
    out.update(arms=list(arms), beam=beam, replay_from=str(replay_from) if replay_from else None, host=socket.gethostname())
    recorded = json.loads((replay_from / f"problem_{row['index']:04d}.json").read_text())["runs"] if replay_from else {}
    for truth in truths:
        for arm in arms:
            if pairs is not None and truth not in pairs.get(arm, ()):
                continue
            computed, asked, t0 = sim.computed, sim.asked, time.time()
            identify = arm.startswith("identify")
            belief = list(worlds) if identify else [nominal]
            run = episode(sim, start, truth, belief, budget, order, identify, beam if arm.endswith("_deep") else 0,
                          recorded.get(f"{arm.removesuffix('_deep')}|{truth}"))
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
    parser.add_argument("--arm", action="append", choices=("identify", "nominal", "identify_deep", "nominal_deep"),
                        help="arms to run (default identify and nominal)")
    parser.add_argument("--deep", type=int, default=0, help="beam width of the deep arms' search (card: 10)")
    parser.add_argument("--pairs", type=Path, help='JSON {"index": {"arm": [true worlds]}}: run only these pairs')
    parser.add_argument("--replay-from", type=Path, help="folder of recorded runs: each run first replays the recorded "
                        "run of its two-push arm on the same problem and true world (see episode)")
    parser.add_argument("--claim", action="store_true", help="share one unit list among several processes: each "
                        "problem is claimed by creating problem_NNNN.claim in --out, and skipped if claimed or saved")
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
    pairs = json.loads(args.pairs.read_text()) if args.pairs else None
    if pairs is not None:
        units = [i for i in units if str(i) in pairs]
    arms = tuple(args.arm or ("identify", "nominal"))
    assert not any(a.endswith("_deep") for a in arms) or args.deep > 0, "deep arms need --deep"
    units = units[args.shard::args.nshards]
    destination = lambda i: args.out / f"problem_{i:04d}.json"
    pending = [i for i in units if not destination(i).exists()]
    print(json.dumps(dict(event="start", units=len(units), pending=len(pending))), flush=True)
    failures = 0
    if args.claim:
        args.out.mkdir(parents=True, exist_ok=True)
    for i in pending:   # each problem in a fresh process, which forks its own helpers
        if args.claim:
            if destination(i).exists():
                continue
            try:
                os.close(os.open(args.out / f"problem_{i:04d}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
        began = time.time()
        proc = multiprocessing.get_context("fork").Process(target=unit, args=(
            args.problems, rows[i], args.world, args.truth or args.world, args.nominal, variants[i], args.config,
            args.primitives, post_restore, args.budget, args.order, args.workers, destination(i), arms, args.deep,
            pairs[str(i)] if pairs is not None else None, args.replay_from))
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
