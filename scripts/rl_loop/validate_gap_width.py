#!/usr/bin/env python3
"""Does gap width (namo.planners.opening.gap_width) track setup pushes? Card EXP-2026-11-29-more-shaped-reward.

Gate before any MORE collection with a shaped reward. On pure 2-push episodes (testset v3, 5 mm margin,
the margin it was built at), every first push on the labelled object is simulated from s0, then every
second push from the result until one opens. A first push is a SETUP when some second push opens, FAIL
when none does, OPEN when it opens on its own. Labels come from this live sweep, not the manifest, so
replay drift cannot mislabel a push. Pushes that move neither the object nor the robot are dropped, as
the search drops them.

Per first push it records q and the current port's reward input (reachable goal fraction) before and
after, and (q, opened) for every second push it simulated. `--summarize` reads the JSONL files and
prints the gate numbers.

Usage:
  validate_gap_width.py --per-tier 40 --shard 0 --nshards 16 --out DIR/part_00.jsonl
  validate_gap_width.py --summarize DIR/part_*.jsonl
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

LABELS = "/common/users/dm1487/scratch_namo/datasets/namo_testset_v3/labels"
MANIFEST = f"{LABELS}/pure2push_v3_search_eval.json"
TIERS = f"{LABELS}/pure2push_gt_divisions_v3_search_eval.json"
CONFIG = f"{REPO}/config/margin_5mm/namo_config_complete_skill15_car_1x.yaml"
ROBOT_HALF = 0.035      # config robot_size [0.035, 0.035]
MARGIN = 0.005          # config/margin_5mm/wavefront_inflation.yaml


def episodes(per_tier, seed):
    man = json.load(open(MANIFEST))
    tiers = json.load(open(TIERS))
    tier_of = {(x, r["object_id"], r["region"]): r["division"] for x, rs in tiers.items() for r in rs}
    by_tier = {}
    for xml, recs in man.items():
        for rec in recs:
            t = tier_of.get((xml, rec["object_id"], rec["region"]))
            if t in ("easy", "medium", "hard"):
                by_tier.setdefault(t, []).append((xml, rec, t))
    rng = random.Random(seed)
    out = []
    for t in ("easy", "medium", "hard"):
        pool = sorted(by_tier[t], key=lambda e: (e[0], e[1]["object_id"]))
        out += rng.sample(pool, min(per_tier, len(pool)))
    return out


def find_object(env, center, tol=0.02):
    obs = env.get_observation()
    best, dist = None, math.inf
    for name in env.get_object_info():
        p = obs.get(f"{name}_pose")
        if name == "robot" or p is None:
            continue
        d = math.hypot(p[0] - center[0], p[1] - center[1])
        if d < dist:
            best, dist = name, d
    return best if dist <= tol else None


def run(a):
    import namo_rl
    from namo.paths import resolve
    from namo.core.xml_goal_parser import extract_goal_with_fallback
    from namo.strategies import PrimitiveGoalStrategy
    from namo.planners.opening.best_first_search import rank_first_pushes_h2, make_action, _unmoved
    from namo.planners.opening.gap_width import gap_width
    from eval_m3 import sample_goal_points, goal_open_pts

    planner = SimpleNamespace(prim=PrimitiveGoalStrategy(data_dir=f"{REPO}/data", primitive_prefix="1x_car_d5_"),
                              scorer=None)
    eps = episodes(a.per_tier, a.seed)[a.shard::a.nshards]
    out = open(a.out, "a")
    for xml, rec, tier in eps:
        t0 = time.time()
        env = namo_rl.RLEnvironment(str(resolve(xml)), CONFIG, False)
        env.reset()
        goal = extract_goal_with_fallback(xml, (-0.5, 1.3, 0.0))
        env.set_robot_goal(*goal)
        env.get_reachable_objects()
        gp = sample_goal_points(env)
        obj = find_object(env, rec["object_center"])
        base = {"xml": xml, "object_id": rec["object_id"], "tier": tier}
        if obj is None or not gp or goal_open_pts(env, gp):
            out.write(json.dumps(dict(base, skipped="no object" if obj is None else "no goal points" if not gp
                                      else "open at s0")) + "\n")
            out.flush()
            continue
        s0 = env.get_full_state()
        q0, b0, r = gap_width(env, gp, ROBOT_HALF, MARGIN)
        f0 = env.count_reachable_points(gp)[0] / len(gp)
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
            q1, b1, _ = gap_width(env, gp, ROBOT_HALF, MARGIN)
            f1 = env.count_reachable_points(gp)[0] / len(gp)
            row = dict(base, edge=int(g.edge_idx), depth=int(g.depth), q0=q0, b0=b0, q1=q1, b1=b1, f0=f0, f1=f1,
                       r=r, opened1=bool(opened1))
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
                    opened2 = goal_open_pts(env, gp)
                    q2, _b2, _ = gap_width(env, gp, ROBOT_HALF, MARGIN)
                    seconds.append([round(q2, 4), bool(opened2)])
                    if opened2:
                        break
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
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        mean_rank = (i + 1 + j) / 2.0
        rank_sum += mean_rank * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def summarize(paths):
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    pushes = [r for r in rows if "kind" in r]
    done = [r for r in rows if r.get("episode_done")]
    skipped = [r for r in rows if "skipped" in r]
    print(f"episodes done {len(done)}, skipped {len(skipped)}, first pushes {len(pushes)}, "
          f"sims {sum(r['sims'] for r in done)}")
    for tier in ("all", "easy", "medium", "hard"):
        P = [r for r in pushes if tier == "all" or r["tier"] == tier]
        S = [r for r in P if r["kind"] == "setup"]
        F = [r for r in P if r["kind"] == "fail"]
        O = [r for r in P if r["kind"] == "open"]
        if not P:
            continue
        print(f"\n{tier}: setups {len(S)}, fails {len(F)}, opens {len(O)}")
        print(f"  AUC setup vs fail, gap-width q after the push      {auc([r['q1'] for r in S], [r['q1'] for r in F]):.3f}")
        print(f"  AUC setup vs fail, change in gap-width q           "
              f"{auc([r['q1'] - r['q0'] for r in S], [r['q1'] - r['q0'] for r in F]):.3f}")
        print(f"  AUC setup vs fail, reachable fraction after (now)  {auc([r['f1'] for r in S], [r['f1'] for r in F]):.3f}")
        rise = lambda R: sum(r["q1"] > r["q0"] + 1e-9 for r in R) / max(1, len(R))
        print(f"  share with q rising: setups {rise(S):.2f}, fails {rise(F):.2f}")
        # Within an episode: does the push with the highest q after it tend to be a setup?
        eps = {}
        for r in P:
            if r["kind"] in ("setup", "fail"):
                eps.setdefault((r["xml"], r["object_id"]), []).append(r)
        hit, base, n = 0, 0.0, 0
        for rs in eps.values():
            if not any(r["kind"] == "setup" for r in rs):
                continue
            top = max(r["q1"] for r in rs)
            tops = [r for r in rs if r["q1"] == top]
            hit += sum(r["kind"] == "setup" for r in tops) / len(tops)
            base += sum(r["kind"] == "setup" for r in rs) / len(rs)
            n += 1
        if n:
            print(f"  top-q push is a setup: {hit / n:.3f} of {n} episodes (a random push: {base / n:.3f})")
    sec = [s for r in pushes for s in r["seconds"]]
    op = [s[0] for s in sec if s[1]]
    cl = [s[0] for s in sec if not s[1]]
    print(f"\nsecond pushes: {len(op)} open, {len(cl)} not")
    if op and cl:
        print(f"  q >= 0.99 when open {sum(v >= 0.99 for v in op) / len(op):.3f}; "
              f"q >= 0.99 when not open {sum(v >= 0.99 for v in cl) / len(cl):.3f}")
        print(f"  AUC open vs not, q after the second push           {auc(op, cl):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tier", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--summarize", nargs="+")
    a = ap.parse_args()
    if a.summarize:
        summarize([p for s in a.summarize for p in glob.glob(s)])
    else:
        run(a)
