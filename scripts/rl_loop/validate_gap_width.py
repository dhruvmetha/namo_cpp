#!/usr/bin/env python3
"""Does gap width (namo.planners.opening.gap_width) track setup pushes? Card EXP-2026-11-29-more-shaped-reward.

Gate before any MORE collection with a shaped reward, revised after the Fable 5.2 review of 2026-11-29.

Population: episodes of MORE's own collection (faithful card, `more_faithful_20261124/raw/w_*.jsonl`), the rooms
and the 1 mm config the shaped reward would be collected on, not the eval set. Drawn with a fixed seed: episodes
MORE solved in 2 pushes (a setup exists) and episodes it left unsolved (where the hard ones are).

Per episode every first push on the episode's object is simulated from s0, then every second push from the
result (no early exit). A first push is a SETUP when some second push opens, FAIL when none does, OPEN when it
opens on its own; labels come from this live sweep. Pushes that move neither the object nor the robot are
dropped, as the search drops them. Per first push: gap-width q and the reachable goal fraction (the port's
current reward input) before and after, and the push depth index; per second push: q and whether it opened.
`--summarize` reads the JSONL files and prints the gate numbers.

Usage:
  validate_gap_width.py --make-list DIR/episodes.json --n2 120 --nu 40
  validate_gap_width.py --episodes DIR/episodes.json --shard 0 --nshards 64 --out DIR/part_000.jsonl
  validate_gap_width.py --summarize 'DIR/part_*.jsonl'
"""
import argparse
import glob
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
for _p in (f"{REPO}/build_python", f"{REPO}/python", f"{REPO}/scripts", f"{REPO}/scripts/sandbox"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RAW = "/common/users/dm1487/scratch_namo/more_faithful_20261124/raw"
CONFIG = f"{REPO}/config/namo_config_complete_skill15_car_1x.yaml"   # MORE collection's config (scorer_beam.CFG), 1 mm


def episodes(n2, nu, seed, n_shards_read=120):
    """(xml, object_id, group): n2 episodes MORE solved in 2 pushes and nu it did not solve, drawn from a
    seeded set of collection shards."""
    files = sorted(glob.glob(f"{RAW}/w_*.jsonl"))
    rng = random.Random(seed)
    two, uns = [], []
    for f in rng.sample(files, min(n_shards_read, len(files))):
        for line in open(f):
            r = json.loads(line)
            key = (r["xml"], r["object_id"])
            if r["solved"] and len(r["plan"]) == 2:
                two.append(key + ("solved_2",))
            elif not r["solved"]:
                uns.append(key + ("unsolved",))
    two.sort(); uns.sort()
    return rng.sample(two, min(n2, len(two))) + rng.sample(uns, min(nu, len(uns)))


def run(a):
    import namo_rl
    from namo.paths import resolve
    from namo.core.xml_goal_parser import extract_goal_with_fallback
    from namo.strategies import PrimitiveGoalStrategy
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action, _unmoved
    from namo.planners.opening.gap_width import gap_width, Grid, inflation_radius
    from eval_m3 import sample_goal_points, goal_open_pts

    r = inflation_radius(CONFIG)
    planner = SimpleNamespace(prim=PrimitiveGoalStrategy(data_dir=f"{REPO}/data", primitive_prefix="1x_car_d5_"),
                              scorer=None)
    eps = [tuple(e) for e in json.load(open(a.episodes))][a.shard::a.nshards]
    out = open(a.out, "a")
    for xml, obj, group in eps:
        t0 = time.time()
        base = {"xml": xml, "object_id": obj, "group": group}
        env = namo_rl.RLEnvironment(str(resolve(xml)), CONFIG, False)
        env.reset()
        goal = extract_goal_with_fallback(xml, (-0.5, 1.3, 0.0))
        env.set_robot_goal(*goal)
        env.get_reachable_objects()
        gp = sample_goal_points(env)
        if not gp or obj not in env.get_object_info() or goal_open_pts(env, gp):
            out.write(json.dumps(dict(base, skipped="no goal points" if not gp else "no object"
                                      if obj not in env.get_object_info() else "open at s0")) + "\n")
            out.flush()
            continue
        grid = Grid(env)
        tc = grid.tolerance_cells(gp, r)
        score = lambda: gap_width(env, gp, r, grid, tc)[0]
        frac = lambda: env.count_reachable_points(gp)[0] / len(gp)
        s0 = env.get_full_state()
        q0, f0 = score(), frac()
        pool1 = rank_first_pushes_h2(planner, env, goal, xml, s0, 2, restrict_obj=(obj,), score=False, raw=True,
                                     region_samples=gp)
        sims = 0
        for o, g, _ in pool1:
            env.set_full_state(s0)
            before = env.get_observation()
            env.step(make_action(o, g))
            sims += 1
            if _unmoved(before, env.get_observation(), o):
                continue
            opened1 = goal_open_pts(env, gp)
            row = dict(base, edge=int(g.edge_idx), depth=int(g.depth), q0=q0, q1=score(), f0=f0, f1=frac(), r=r,
                       opened1=bool(opened1))
            seconds = []
            if not opened1:
                s1 = env.get_full_state()
                pool2 = rank_first_pushes_h2(planner, env, goal, xml, s1, 1, restrict_obj=(obj,), score=False,
                                             raw=True, region_samples=gp)
                for o2, g2, _ in pool2:
                    env.set_full_state(s1)
                    before2 = env.get_observation()
                    env.step(make_action(o2, g2))
                    sims += 1
                    if _unmoved(before2, env.get_observation(), o2):
                        continue
                    seconds.append([round(score(), 4), bool(goal_open_pts(env, gp))])
            row["kind"] = "open" if opened1 else ("setup" if any(s[1] for s in seconds) else "fail")
            row["seconds"] = seconds
            out.write(json.dumps(row) + "\n")
        out.write(json.dumps(dict(base, episode_done=True, sims=sims, seconds_wall=round(time.time() - t0, 1),
                                  n_first=len(pool1))) + "\n")
        out.flush()


def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie): the Mann-Whitney AUC."""
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def episode_stats(rs):
    S = [r for r in rs if r["kind"] == "setup"]
    F = [r for r in rs if r["kind"] == "fail"]
    pairs_same_depth = [(s["q1"], f["q1"]) for s in S for f in F if s["depth"] == f["depth"]]
    wd = (sum((a > b) + 0.5 * (a == b) for a, b in pairs_same_depth), len(pairs_same_depth))
    return {"q": auc([r["q1"] for r in S], [r["q1"] for r in F]),
            "frac": auc([r["f1"] for r in S], [r["f1"] for r in F]),
            "depth": auc([r["depth"] for r in S], [r["depth"] for r in F]),
            "within_depth": wd, "n_setup": len(S), "n_fail": len(F),
            "q_constant": max(r["q1"] for r in rs) - min(r["q1"] for r in rs) < 1e-6}


def tier_of(stats):
    d = stats["n_setup"] / max(1, stats["n_setup"] + stats["n_fail"])
    return "hard" if d < 0.05 else ("medium" if d < 0.30 else "easy")


def summarize(paths, reps=2000, seed=0):
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    pushes = [r for r in rows if "kind" in r]
    done = [r for r in rows if r.get("episode_done")]
    print(f"episodes done {len(done)}, skipped {sum('skipped' in r for r in rows)}, first pushes {len(pushes)}, "
          f"simulator calls {sum(r['sims'] for r in done)}")
    by_ep = {}
    for r in pushes:
        by_ep.setdefault((r["xml"], r["object_id"]), []).append(r)
    eps = {k: episode_stats(v) for k, v in by_ep.items()}
    usable = {k: s for k, s in eps.items() if s["n_setup"] and s["n_fail"]}
    print(f"episodes with at least one setup and one fail: {len(usable)} of {len(eps)}")
    rng = random.Random(seed)
    for tier in ("all", "easy", "medium", "hard"):
        E = {k: s for k, s in usable.items() if tier == "all" or tier_of(s) == tier}
        if not E:
            continue
        rooms = {}
        for k, s in E.items():
            rooms.setdefault(k[0], []).append(s)
        room_list = list(rooms.values())

        def mean_of(sample, f):
            v = [f(s) for group in sample for s in group]
            v = [x for x in v if x == x]
            return sum(v) / len(v) if v else float("nan")

        def within(sample):
            num = sum(s["within_depth"][0] for g in sample for s in g)
            den = sum(s["within_depth"][1] for g in sample for s in g)
            return num / den if den else float("nan")

        stats = {"q": lambda s: s["q"], "frac": lambda s: s["frac"], "depth": lambda s: s["depth"],
                 "q - frac": lambda s: s["q"] - s["frac"], "q - depth": lambda s: s["q"] - s["depth"]}
        boots = {name: [] for name in list(stats) + ["within-depth q"]}
        for _ in range(reps):
            sample = [rng.choice(room_list) for _ in room_list]
            for name, f in stats.items():
                boots[name].append(mean_of(sample, f))
            boots["within-depth q"].append(within(sample))
        print(f"\n{tier}: {len(E)} episodes in {len(room_list)} rooms, "
              f"setups {sum(s['n_setup'] for s in E.values())}, fails {sum(s['n_fail'] for s in E.values())}")
        for name in boots:
            point = within(room_list) if name == "within-depth q" else mean_of(room_list, stats[name])
            b = sorted(x for x in boots[name] if x == x)
            lo, hi = (b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]) if b else (float("nan"),) * 2
            print(f"  per-episode AUC setup vs fail, {name:16s} {point:6.3f}   95% room bootstrap [{lo:.3f}, {hi:.3f}]")
    hard_all = [s for s in eps.values() if s["n_setup"] and tier_of(s) == "hard"]
    if hard_all:
        print(f"\nhard episodes with q constant over first pushes: {sum(s['q_constant'] for s in hard_all)} "
              f"of {len(hard_all)}")
    states = [(r["q1"], r["opened1"]) for r in pushes] + [tuple(s) for r in pushes for s in r["seconds"]]
    hi_q = [o for q, o in states if q >= 0.99]
    opened = [q for q, o in states if o]
    print(f"\nall simulated states {len(states)}: P(open | q >= 0.99) = "
          f"{sum(hi_q) / max(1, len(hi_q)):.3f} of {len(hi_q)}, P(q >= 0.99 | open) = "
          f"{sum(q >= 0.99 for q in opened) / max(1, len(opened)):.3f} of {len(opened)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n2", type=int, default=120)
    ap.add_argument("--nu", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--episodes", help="the list --make-list wrote")
    ap.add_argument("--make-list", help="draw the episode list once and write it here")
    ap.add_argument("--summarize", nargs="+")
    a = ap.parse_args()
    if a.make_list:
        json.dump(episodes(a.n2, a.nu, a.seed), open(a.make_list, "w"))
    elif a.summarize:
        summarize([p for s in a.summarize for p in glob.glob(s)])
    else:
        run(a)
