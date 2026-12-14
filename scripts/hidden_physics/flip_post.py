#!/usr/bin/env python3
"""Checks on a merged flip_check.py directory (one world family), and the problems each world loses.

- control: for each world named in --controls (a copy whose physics equals the frozen scene, e.g. dm010), every first
  push must give the same `opened` and `reachable` as the frozen rerun in the same file; prints the count that differ
  and the largest block and car shift in mm.
- cross-source: for each --other directory (the same problems run on another machine), the count of pushes whose
  `opened` differs, per world, frozen included.
- lost: per world, the one-push problems where no first push opens (--lost-out JSON {world: [index, ...]}), the input
  for the two-push map of one-push problems (hp2.sbatch KIND=map2one).

Usage: python scripts/hidden_physics/flip_post.py <merged dir>/results --controls dm010 --lost-out lost.json \
    [--other <dir> ...]
"""
import argparse, glob, json, math, os, collections
p = argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("--controls", nargs="*", default=[])
p.add_argument("--lost-out"); p.add_argument("--other", nargs="*", default=[])
a = p.parse_args()
key = lambda r: tuple(r["action"])
def dist(p, q): return math.hypot(p[0] - q[0], p[1] - q[1])
ctl = collections.defaultdict(lambda: dict(problems=0, pushes=0, opened_diff=0, reach_diff=0, max_pose_mm=0.0, max_robot_mm=0.0, problems_diff=set()))
lost = collections.defaultdict(list); worlds_seen = set(); n = 0
for f in sorted(glob.glob(a.root + "/problem_*.json")):
    d = json.load(open(f)); runs = d["runs"]; n += 1
    F = {key(r): r for r in runs["frozen"]}
    for w, rows in runs.items():
        if w == "frozen": continue
        worlds_seen.add(w)
        if not any(r["opened"] for r in rows): lost[w].append(d["index"])
    for w in a.controls:
        if w not in runs: continue
        c = ctl[w]; c["problems"] += 1
        for r in runs[w]:
            q = F[key(r)]; c["pushes"] += 1
            if r["opened"] != q["opened"]: c["opened_diff"] += 1; c["problems_diff"].add(d["index"])
            if r.get("reachable") != q.get("reachable"): c["reach_diff"] += 1
            for k, m in (("pose", "max_pose_mm"), ("robot", "max_robot_mm")):
                if r.get(k) and q.get(k):
                    if isinstance(r[k], dict):
                        dd = max(dist(r[k][o], q[k][o]) for o in r[k])
                    else: dd = dist(r[k], q[k])
                    c[m] = max(c[m], 1000 * dd)
print(f"{n} problems, worlds {sorted(worlds_seen)}")
for w, c in ctl.items():
    print(f"control {w}: problems {c['problems']} pushes {c['pushes']} opened differs {c['opened_diff']} (problems {sorted(c['problems_diff'])}) reachable differs {c['reach_diff']} max block shift {c['max_pose_mm']:.3f} mm max car shift {c['max_robot_mm']:.3f} mm")
for o in a.other:  # cross-source: same file names, compare opened per world/push
    diff = collections.Counter(); tot = collections.Counter()
    for f in sorted(glob.glob(o + "/problem_*.json")):
        g = os.path.join(a.root, os.path.basename(f))
        if not os.path.exists(g): continue
        A, B = json.load(open(f))["runs"], json.load(open(g))["runs"]
        for w in set(A) & set(B):
            BA = {key(r): r["opened"] for r in B[w]}
            for r in A[w]:
                tot[w] += 1; diff[w] += r["opened"] != BA.get(key(r))
    print(f"cross-source {o}: " + ", ".join(f"{w} {diff[w]}/{tot[w]}" for w in sorted(tot)))
if a.lost_out:
    json.dump({w: sorted(v) for w, v in sorted(lost.items())}, open(a.lost_out, "w"))
    print("lost one-push problems per world:", {w: len(v) for w, v in sorted(lost.items())})
