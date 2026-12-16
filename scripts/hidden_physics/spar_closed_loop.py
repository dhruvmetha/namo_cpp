#!/usr/bin/env python3
"""SPAR's search mode in a closed loop with a believed simulator, up to 10 executed pushes (card EXP-2026-12-14, run 2).

Each step runs SPAR's registered best-first search (hy5u-no-family-local-edge-keyhole600-1mm-v1: prior model, hmax 2,
3000 calls, mean5, raw q, discount off, no-op dedupe and jam pruning on, open at 20% of the target points) from the
TRUE state in the believed level's simulator, executes the first push of the plan it finds in the true world, and
searches again from what it sees. A search that finds no plan (call cap or nothing left to try) ends the run: gave_up.
The run also ends at the open or at --budget executed pushes. A push that fails or moves nothing still costs a push;
a push that leaves the true state unchanged is left out of the next search's first layer until the state changes
(closed_loop.py's tabu), since the search would otherwise pick it again from the same state.

Two arms per seed (the seed is the registered checkpoint):
- spar_search_nominal_s<k>: believes the family's control level throughout;
- spar_search_updated_s<k>: starts believing every level of the family. After each executed push it keeps the levels
  whose prediction of that push puts the pushed block and the car within 1 mm and 0.5 degrees of what happened
  (closed_loop.close); if none does, the closest one (the larger of the two position errors). It searches in the
  best-fit kept level: the smallest sum, over executed pushes, of the larger of the pushed block's and the car's
  position errors in mm, ties to the control level, then list order. Before any push that is the control level, so
  push 1 is the nominal arm's.

A unit is one (problem, family, seed): both arms in every true world of the family, the family's levels plus its
whole-scene draws (which are never candidates, so the model class is wrong there by design); the frozen scene runs
in the mass family (its control level dm010 has the frozen physics). Searches are cached by (believed level, state,
tabu) and simulated pushes by (world, state, push) within a unit, which changes no decision: push 1's search, for
instance, is shared by every world and both arms.

Rows go to <out>/<world>/<arm>/problem_NNNN.jsonl in the layout of run_one_keyhole_frozen.py, so report_policy.py and
report_rule2.py read them: total_calls is the number of executed pushes. Each step also records its search's calls,
end and plan length. A unit whose rows all exist is skipped.

Usage:
  python scripts/hidden_physics/spar_closed_loop.py --problems <input/one_keyhole> --variants <keyhole600_variants_v2> \
      --config <yaml> --post-restore-ids ids.json --arms spar_arms.json --out <dir> [--family mass ...] \
      [--truth dm050 ...] [--only-index 3 ...] [--shard 0 --nshards 8] [--workers 32]
--arms is a JSON list of {"seed": k, "checkpoint": path, "seed_base": n}.
"""

import argparse
import json
import math
import multiprocessing
import os
import random
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for path in (REPO / "scripts/pipeline", REPO / "scripts/sandbox", REPO / "python", REPO / "build_python",
             REPO / "scripts/hidden_physics"):
    sys.path.insert(0, str(path))

from closed_loop import close, pkey, poses, still  # noqa: E402

WHOLE = lambda prefix: tuple(f"{prefix}{i:02d}" for i in range(10))  # noqa: E731
FAMILIES = {
    "mass": dict(levels=("dm010", "dm020", "dm030", "dm050", "dm100", "dm500"), control="dm010",
                 scenes=WHOLE("wm") + ("frozen",)),
    "floor": dict(levels=("df05", "df10", "df15", "df20"), control="df10", scenes=()),
    "car": dict(levels=("dc02", "dc05", "dc10", "dc15"), control="dc10", scenes=WHOLE("wc")),
    "wall": dict(levels=("dw02", "dw05", "dw10", "dw15"), control="dw10", scenes=WHOLE("ww")),
    "block": dict(levels=("db02", "db05", "db10", "db15"), control="db10", scenes=WHOLE("wb")),
}
ARMS = ("nominal", "updated")
SEARCH = dict(prior="model", hmax=2, sim_budget=3000, agg="mean5", combine="q", raw=True, dive_bonus=0.0, discount="off",
              gamma=0.65, tau=1.0, eps=0.001, w0_mode="one", free_strike_q=2.0, child_patience=1, dedupe_noop=True,
              prune_jam_depth=True, success="region", target_fraction=0.2)
PLANNERS = {}


def arm_name(arm, seed):
    return f"spar_search_{arm}_s{seed}"


def model_planner(checkpoint, config, primitives):
    import eval_bestfirst as sandbox
    from namo.strategies import PrimitiveGoalStrategy

    if checkpoint not in PLANNERS:
        sandbox.CFG, sandbox.DATA_DIR = config, primitives
        planner, device, _ = sandbox._make_planner("model", checkpoint, 3)
        if str(device) != "cpu":
            raise ValueError(f"one-keyhole runs score on CPU, got {device}")
        planner.prim = PrimitiveGoalStrategy(data_dir=primitives, primitive_prefix="1x_car_d5_")
        PLANNERS[checkpoint] = planner
    return PLANNERS[checkpoint]


class Unit:
    """One problem's worlds, SPAR's planner, and the unit-wide caches of searches and simulated pushes."""

    def __init__(self, problems, row, worlds, variants, config, post_restore, planner, seed_base):
        from eval_m3 import goal_open_pts
        from run_one_keyhole_frozen import initialize

        self.envs, self.xmls = {}, {}
        for w in worlds:   # initialize() checks every world takes the frozen scene's certified start
            env, xml, goal, _, self.start, task, _ = initialize(problems, row, config, post_restore, variants.get(w))
            self.envs[w], self.xmls[w] = env, xml
        self.goal, self.doors, self.samples = goal, tuple(task["boundary_objects"]), task["target_samples"]
        self.points = [p[:2] for p in self.samples]
        self.is_open = lambda e: goal_open_pts(e, self.points)
        self.planner, self.seed_base = planner, seed_base
        self.searches, self.pushes = {}, {}
        self.search_calls = self.push_calls = 0

    @staticmethod
    def key(state):
        return np.asarray(state.qpos).tobytes()

    def sim(self, world, state, push):
        """One push in `world` from `state`, cached."""
        from namo.planners.opening.best_first_search import make_action
        k = (world, self.key(state), *pkey(push))
        if k not in self.pushes:
            env = self.envs[world]
            env.set_full_state(state)
            before = poses(env)
            info = env.step(make_action(*push)).info or {}
            after = poses(env)
            self.push_calls += 1
            self.pushes[k] = dict(opened=bool(self.is_open(env)), failure=str(info.get("failure_reason", "")),
                                  moved=not still(before, after), poses=after, state=env.get_full_state())
        return self.pushes[k]

    def search(self, world, state, tabu):
        """SPAR's best-first search in `world` from `state`, first-layer pushes in `tabu` left out, cached."""
        import namo.planners.opening.best_first_search as bfs
        k = (world, self.key(state), frozenset(tabu))
        if k in self.searches:
            return self.searches[k]
        original, layer = bfs.candidates, [0]

        def first_layer_without_tabu(*args, **kwargs):
            pool, value, grid = original(*args, **kwargs)
            layer[0] += 1
            if layer[0] == 1:   # solve_scene asks for the root pool first, then one pool per expanded state
                pool = [(o, g, q) for o, g, q in pool if (o, int(g.edge_idx), int(g.depth)) not in tabu]
            return pool, value, grid

        solution, s = {}, SEARCH
        bfs.candidates = first_layer_without_tabu if tabu else original
        try:
            solved, calls, plan_len, _, end = bfs.solve_scene(
                self.planner, self.envs[world], self.goal, self.xmls[world], state, s["hmax"], s["sim_budget"],
                s["prior"], s["agg"], s["combine"], random.Random(self.seed_base), restrict_obj=self.doors,
                is_open=self.is_open, raw=s["raw"], dive_bonus=s["dive_bonus"], discount=s["discount"],
                gamma=s["gamma"], tau=s["tau"], g_table=None, eps=s["eps"], w0_mode=s["w0_mode"],
                free_strike_q=s["free_strike_q"], child_patience=s["child_patience"], dedupe_noop=s["dedupe_noop"],
                prune_jam_depth=s["prune_jam_depth"], region_samples=self.samples, solution_out=solution)
        finally:
            bfs.candidates = original
        self.search_calls += calls
        self.searches[k] = dict(push=solution["plan"][0] if solved else None, calls=calls, end=end, plan_len=plan_len)
        return self.searches[k]


def best_fit(belief, fit, levels, control):
    return min(belief, key=lambda c: (fit[c], c != control, levels.index(c)))


def episode(unit, truth, arm, levels, control, budget):
    state, tabu, steps, pin, end, calls, last = unit.start, set(), [], None, "budget", 0, None
    belief = list(levels) if arm == "updated" else [control]
    fit = {c: 0.0 for c in belief}
    for t in range(1, budget + 1):
        world = best_fit(belief, fit, levels, control)
        found = unit.search(world, state, tabu)
        calls += found["calls"]
        if found["push"] is None:
            end, last = "gave_up", dict(world=world, search_calls=found["calls"], search_end=found["end"])
            break
        push = found["push"]
        real = unit.sim(truth, state, push)
        step = dict(action=list(pkey(push)), world=world, search_calls=found["calls"], search_end=found["end"],
                    plan_len=found["plan_len"], opened=real["opened"], failure=real["failure"], moved=real["moved"])
        if arm == "updated":
            predicted = {c: unit.sim(c, state, push) for c in belief}
            error = {c: max(1000 * math.dist(predicted[c]["poses"][n][:2], real["poses"][n][:2])
                            for n in (push[0], "robot")) for c in belief}
            keep = [c for c in belief if close(predicted[c]["poses"][push[0]], real["poses"][push[0]])
                    and close(predicted[c]["poses"]["robot"], real["poses"]["robot"])]
            if not keep:
                keep = [min(belief, key=lambda c: error[c])]   # closed_loop.py: the closest, first in belief order
                step["belief_fallback"] = True
            for c in keep:
                fit[c] += error[c]
            belief = keep
            step.update(belief=list(belief), error_mm={c: round(e, 3) for c, e in error.items()})
            if pin is None and belief == [truth]:
                pin = t
        steps.append(step)
        if real["moved"]:
            tabu = set()
        else:
            tabu.add(pkey(push))
        state = real["state"]
        if real["opened"]:
            end = "opened"
            break
    return dict(end=end, solved=end == "opened", pushes=len(steps), search_calls=calls, belief_end=list(belief), pin=pin,
                steps=steps, gave_up_search=last)


def destination(out, world, arm, seed, index):
    return out / world / arm_name(arm, seed) / f"problem_{index:04d}.jsonl"


def run_unit(problems, row, family, arm_spec, variants, config, primitives, post_restore, budget, truths, out):
    import torch
    torch.set_num_threads(1)
    began = time.time()
    spec = FAMILIES[family]
    levels, control = list(spec["levels"]), spec["control"]
    planner = model_planner(arm_spec["checkpoint"], config, primitives)
    unit = Unit(problems, row, list(dict.fromkeys(levels + truths)), variants, config, post_restore, planner,
                arm_spec["seed_base"])
    built = time.time() - began
    runs = {(truth, arm): episode(unit, truth, arm, levels, control, budget) for truth in truths for arm in ARMS}
    seconds = round(time.time() - began, 1)
    for (truth, arm), run in runs.items():
        path = destination(out, truth, arm, arm_spec["seed"], row["index"])
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(index=row["index"], problem_id=row["problem_id"], horizon=row["horizon"],
                      difficulty=row["difficulty"], template=row["template"], arm=arm_name(arm, arm_spec["seed"]),
                      variant=truth, family=family, candidates=levels, control=control,
                      total_calls=run["pushes"], budget=budget, checkpoint=arm_spec["checkpoint"],
                      seed_base=arm_spec["seed_base"], search=SEARCH, unit_seconds=seconds,
                      unit_build_seconds=round(built, 1), unit_search_calls=unit.search_calls,
                      unit_push_calls=unit.push_calls, unit_searches=len(unit.searches), **run)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record) + "\n")
        temporary.replace(path)
    return dict(index=row["index"], family=family, seed=arm_spec["seed"], seconds=seconds, build=round(built, 1),
                search_calls=unit.search_calls, push_calls=unit.push_calls, searches=len(unit.searches),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                solved={f"{arm}|{truth}": r["solved"] for (truth, arm), r in runs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--problems", required=True, type=Path)
    parser.add_argument("--variants", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--primitives", default=str(REPO / "data"))
    parser.add_argument("--post-restore-ids", required=True, type=Path)
    parser.add_argument("--arms", required=True, type=Path, help='JSON list of {"seed", "checkpoint", "seed_base"}')
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES), help="default: all five")
    parser.add_argument("--truth", action="append", help="only these true worlds (smoke tests); default: the family's")
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--only-index", type=int, action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shuffle-seed", type=int, default=20261215)
    parser.add_argument("--seed", type=int, action="append", help="only these arm seeds")
    parser.add_argument("--list-pending", action="store_true", help="print the pending units (index family seed), "
                        "in run order, and exit")
    args = parser.parse_args()

    os.environ["NAMO_CFG"] = args.config   # the scorer reads its render config when it is built
    rows = [json.loads(line) for line in (args.problems / "manifest.jsonl").read_text().splitlines() if line]
    assert all(row["index"] == i for i, row in enumerate(rows))
    arms = [a for a in json.loads(args.arms.read_text()) if not args.seed or a["seed"] in args.seed]
    post_restore = set(json.loads(args.post_restore_ids.read_text()))
    variants = {}
    for line in (args.variants / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        variants.setdefault(entry["index"], {})[entry["variant"]] = dict(entry, root=str(args.variants))
    families = args.family or list(FAMILIES)
    truths = {f: [w for w in FAMILIES[f]["levels"] + FAMILIES[f]["scenes"] if not args.truth or w in args.truth]
              for f in families}
    units = [(i, f, a) for i in (args.only_index or range(len(rows))) for f in families if truths[f] for a in arms]
    random.Random(args.shuffle_seed).shuffle(units)
    units = units[args.shard::args.nshards]
    pending = [(i, f, a) for i, f, a in units if not all(destination(args.out, w, arm, a["seed"], i).exists()
                                                          for w in truths[f] for arm in ARMS)]
    if args.list_pending:
        for i, f, a in pending:
            print(i, f, a["seed"])
        return
    print(json.dumps(dict(event="start", shard=args.shard, units=len(units), pending=len(pending))), flush=True)
    failures = 0
    # Long full runs give every unit its own process from outside (spar.sbatch: --list-pending, then one invocation
    # per unit): a long-lived worker keeps the memory high-water mark of the largest unit it ran, and 56 such workers
    # hit the 300 GB limit of SLURM 2055999. Python 3.11's max_tasks_per_child broke the pool on worker replacement.
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(pending))),
                             mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(run_unit, args.problems, rows[i], f, a, variants[i], args.config, args.primitives,
                               post_restore, args.budget, truths[f], args.out): (i, f, a["seed"]) for i, f, a in pending}
        for future in as_completed(futures):
            i, f, seed = futures[future]
            try:
                print(json.dumps(dict(event="saved", **future.result())), flush=True)
            except Exception as exc:
                failures += 1
                print(json.dumps(dict(event="failed", index=i, family=f, seed=seed, error=repr(exc))), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
