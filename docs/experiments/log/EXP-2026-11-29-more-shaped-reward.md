---
type: experiment
status: dropped
created: 2026-11-29
updated: 2026-11-29
metric: "Gate: on pure 2-push episodes (testset v3, 5 mm margin), AUC of gap-width q after a first push for setup vs failed pushes, the same for the port's current reward input (reachable goal fraction), share of episodes whose top-q push is a setup against a random push, and agreement of q = 1 with the opening test on second pushes. If the gate passes: frozen one-keyhole 600 at 1 mm, success within K simulator calls by horizon and tier, MORE with gap-width shaping against MORE without it and against SPAR."
tags:
  - experiment
  - one-keyhole
  - external-baseline
  - more
---

# MORE with its reward shaping restored

[USER 2026-11-29] "I think MORE entirely works on reward shaping yeah?", then on the plan to give MORE a dense reward: "How do we set this up?", then "Go for it. Can you validate this with Fable 5.2 high". On the fairness axis: "Sim budget is kind of weak".

Follows [EXP-2026-11-24-more-faithful](EXP-2026-11-24-more-faithful.md) and [EXP-2026-11-27-more-spar-equal-rooms](EXP-2026-11-27-more-spar-equal-rooms.md).

## Why

MORE's tree reward is 0.2 × clamp(q, 0, 1) + 1 when the target is graspable, where q is its grasp network's score of the target (`arc-l/more mcts/push.py:60-69`). Inside the tree the +1 needs q > 1.0 (`constants.py:40`), while the robot grasps at q > 0.8 (`constants.py:41`, `more_main.py:414`), and the grasp head ends in a linear layer (`vision/backbone_utils.py`, `grasp-head-conv2`). So MORE's tree mostly climbs a dense, learned score that rises as clutter around the target clears.

Our port put the reachable goal-sample fraction in q's place (`more_vendor.py` `NamoPushState.push_result`). An opening needs at least 20% of the goal points, so every push that does not open scores under 0.04. In the equal-states MORE training file (5,461,401 labelled pushes) 44.1% of labels are exactly 0, 20.8% are above 0 and at most 0.04, 5.5% are setups at 0.52-0.6 and 29.6% open at 1.04-1.2, with nothing in between. The port turned a shaped-reward method into a sparse one.

## Plan

1. Gap width as q (`python/namo/planners/opening/gap_width.py`): how large a robot could still pass the opening test. D(c) = min over obstacle boxes of max(|lx| - hx, |ly| - hy) at each cell centre of the wavefront grid, the box-frame distance the wavefront's rotated-box inflation tests. The opening test at inflation t: the cells {D > t} joined 8-connected from the robot's cell, and a goal point counts when a reachable cell centre lies within the goal tolerance (the inflation radius r) of it, passing at max(1, ceil(0.2 n)) of the n points. t* is the largest t <= r at which it passes; q = clamp(t* / r, 0, 1), so q = 1 exactly when the real test passes. No simulator call; about 4 ms per state.
2. Gate (`scripts/rl_loop/validate_gap_width.py`). Population: 160 episodes of MORE's own collection (`more_faithful_20261124/raw`, seed 20261129; 120 that MORE solved in two pushes, 40 it left unsolved; 158 rooms; list `more_shaped_20261129/validate/episodes.json`), at the 1 mm config MORE collects with. Every first push on the episode's object from s0, then every second push from each result (no early exit); setup, fail and open come from this live sweep. No-op pushes are dropped. Tiers from the live setup density (setups over setups plus fails among first pushes: hard < 5%, medium 5-30%, easy >= 30%, the v3 rule).
3. Pass bar, fixed before any gate result (revised after the review below; the first bar was written before any result too): for all episodes and for each tier, (a) the mean over episodes of the per-episode AUC of q after the push, setup vs fail, has a room-bootstrap lower 95% bound above 0.60; (b) the lower bound of AUC(q) minus AUC(reachable fraction) is above 0; (c) q's AUC over setup and fail pairs at the same push depth has a lower bound above 0.50, since PushNet already outputs one value per depth and the reward has to add what depth does not; (d) q varies across first pushes in at least 80% of hard episodes; (e) P(open | q >= 0.99) and P(q >= 0.99 | open) are both at least 0.95. AUC(q) minus AUC(depth) is reported, not required.
4. If the gate passes, shaped MORE runs as its own arm ("MORE + gap-width reward") next to the literal port, and next to a third arm with q = reachable fraction / 0.2. That third arm moves the port's opening bar to q = 1, where MORE's sits (`constants.py:40`), so partial credit can reach 0.2 as in MORE instead of 0.04. Then: a flag in the port that selects q in `push_result` (collection and MORE's deploy search), with a test that the default reproduces existing rows; collection on the faithful card's room order; H5; PushNet seeds 1-3 with MORE's recipe; eval on the 600 frozen problems with MORE as written, the verifier stop and the network alone. The collection budget is open. The user called equal simulator calls weak, so the proposal is MORE's full collection size (about 43M calls on all 85,689 rooms), cut to the equal-states subset as before.

## Review (Fable 5.2, high effort, 2026-11-29)

[USER 2026-11-29] "Can you validate this with Fable 5.2 high". Verdict: sound with fixes. The reviewer swept three v3 episodes against the C++ and found the following; each code finding was checked against the source before it was fixed.

- Cell centres: the first version sampled D at `origin + i*res`, a cell corner; the C++ tests `+ 0.5*res` (`wavefront_grid.cpp:255-256`, `wavefront_planner.cpp` footprint). Fixed.
- Goal points: the first version mapped points with `round`; the C++ uses `floor` (`wavefront_grid.hpp:110-116`). Fixed.
- Wrong reference test: the first version joined goal-sample cells to the snapshot's robot region, but the opening test (`goal_open_pts`) runs the planner's BFS from the robot's own cell and counts a point when any reachable cell centre lies within the goal tolerance r (`push_primitive_executor.cpp` count_reachable_points, `wavefront_planner.cpp:280-304`). q is now defined against that test. Checked on 87 states of four collection episodes: the configured r = 3.6 cm (robot 3.5 cm + 1 mm) matches the C++ count on the opened/closed call in 86 of 87 states; no other r does better. The one miss is open by this geometry up to r = 3.7 cm and closed by the C++ count, cause not found.
- Population and margin: the first gate ran on testset v3 at 5 mm, while MORE collects at 1 mm on its own rooms. Moved to collection episodes at 1 mm, which also keeps the eval set out of the reward's design.
- Statistics: pooled AUC across episodes is confounded by scene (one episode's fails outranked another's setups), there was no trivial control, and the early exit biased the second-push table. Now per-episode AUC with a room bootstrap, depth and reachable-fraction controls, and no early exit.
- Faithfulness: MORE uses one score for both the partial credit and the +1 (`mcts/push.py:60-69`); gap width keeps that, since q = 1 is the opening test. MORE's own score also zeroes colliding grasps and halves crowded ones (`mcts_utils.py:752-806`), which gap width does not copy, and nobody has measured how dense MORE's score is below its threshold. So the shaped arm is "MORE + our shaped reward", not "MORE's shaping restored". The reviewer also pointed to the cheaper fix in plan item 4 (q = fraction / 0.2).
- Flat or falling q: in the reviewer's sweep (first version), q was constant over every push of one hard episode and fell after every first push in another. Gate items (c) and (d) test for this.
- Reward scale: the gap between fail and setup q in one episode was at most 0.047 against a UCT constant of √2 (`constants.py:48`), so the shaping acts mostly through the training labels (`more_vendor.py` tree_rows), not tree selection.

## Run

First version smoke (one hard v3 episode at 5 mm, before the review's fixes, so superseded): 2,275 simulator calls in 12 min; 2 setups and 38 fails among 40 first pushes that moved anything; AUC of q, setup vs fail, 0.62 against 0.50 for the reachable fraction.

After the fixes, q was checked against the opening test on 87 states of four collection episodes at 1 mm: the opened/closed call agrees in 86 (scratchpad `fit_r.py`). The episode list for the gate was drawn (`more_shaped_20261129/validate/episodes.json`), and a timing smoke ran one collection episode with no early exit (`validate/smoke2.jsonl`, 2,935 simulator calls): 10 setups and 25 fails; per-episode AUC of q 0.33 (setups scored lower than fails), reachable fraction 0.50, push depth 0.54, q among same-depth pairs 0.25; all 31 states with q >= 0.99 were open, 31 of 34 open states had q >= 0.99. The gate itself (`validate/validate.sbatch`) was never submitted.

## Result

Dropped before any collection [USER 2026-11-29: "Is this going away from the true MORE", then "Why not just a sparse reward?", and on the rescaled arm "Do we even need this?"]. Gap width is a reward we designed after MORE lost, which MORE's method never had and SPAR does not get, so it would be "MORE plus our reward", not MORE. The one collection episode measured with the fixed code ranked setups below fails.

The rescaled arm (q = reachable fraction / 0.2) is not run either: a setup usually leaves the goal unreachable, so its fraction is 0 and rescaling gives it nothing (AUC of the fraction, setup vs fail: 0.50 in both smokes, 0.50 and 0.60 in the reviewer's two episodes). A pure sparse arm (0, or 1.2 on an opening) is not run because the port already is close to sparse: with an exact opening test, a push that does not open scores at most 0.04, and MORE's partial credit came from its grasp score being a soft prediction of an uncertain grasp.

So the MORE of EXP-2026-11-24 and EXP-2026-11-27 stays the reported MORE, with its departures from arc-l/more listed in [EXP-2026-11-27](EXP-2026-11-27-more-spar-equal-rooms.md). The code stays on main for reference: `python/namo/planners/opening/gap_width.py` (q against the real opening test) and `scripts/rl_loop/validate_gap_width.py` (the gate: live first and second push sweep, per-episode AUC with a room bootstrap, depth and reachable-fraction controls).
