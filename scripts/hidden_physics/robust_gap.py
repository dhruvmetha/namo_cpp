"""Method-independent gaps from saved flip-check outcomes (one-push problems, mixed CoM+friction worlds).
oracle: a push that opens exists in the true world. robust (leave-one-out): the single push that opens in the most
OTHER worlds, tested on the held-out world. nominal: a push drawn uniformly from those that open at nominal physics.
"""
import json, glob, sys, collections
root = sys.argv[1]
T = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(root + "/results/problem_*.json")):
    d = json.load(open(f))
    runs = d["runs"]
    worlds = [w for w in runs if w != "frozen"]
    key = lambda r: tuple(r["action"])
    acts = [key(r) for r in runs["frozen"]]
    O = {w: {key(r): r["opened"] for r in runs[w]} for w in runs}
    if any(set(O[w]) != set(acts) for w in worlds):
        T[d["difficulty"]]["skipped"].append(1); continue
    nom = [a for a in acts if O["frozen"][a]]
    t = T[d["difficulty"]]
    t["nom_exists"].append(1.0 if nom else 0.0)
    for w in worlds:
        t["oracle"].append(float(any(O[w].values())))
        t["random"].append(sum(O[w].values()) / len(acts))
        t["nominal_avg"].append(sum(O[w][a] for a in nom) / len(nom) if nom else 0.0)
        others = [v for v in worlds if v != w]
        score = lambda a: (sum(O[v][a] for v in others), O["frozen"][a])
        best = max(acts, key=score)
        t["robust_loo"].append(float(O[w][best]))
        # best nominal-only tie-break: opener at nominal with most margin unknown -> skip
    # in-sample: does ONE push open in every world where any push opens?
    solv = [w for w in worlds if any(O[w].values())]
    t["one_push_covers_all"].append(float(any(all(O[w][a] for w in solv) for a in acts)) if solv else 1.0)
    t["n_openers_nom"].append(len(nom)); t["n_openers_var"].append(sum(sum(O[w].values()) for w in worlds) / len(worlds))
m = lambda x: 100 * sum(x) / len(x)
print(f"{'tier':8}{'n':>5}{'oracle':>8}{'robust':>8}{'nominal':>9}{'random':>8}{'covers':>8}{'openers nom->var':>20}")
for tier in ("easy", "medium", "hard"):
    t = T[tier]; n = len(t["nom_exists"])
    print(f"{tier:8}{n:5d}{m(t['oracle']):8.1f}{m(t['robust_loo']):8.1f}{m(t['nominal_avg']):9.1f}{m(t['random']):8.1f}"
          f"{m(t['one_push_covers_all']):8.1f}{sum(t['n_openers_nom'])/n:12.1f} ->{sum(t['n_openers_var'])/n:6.1f}  skipped={len(t['skipped'])}")
