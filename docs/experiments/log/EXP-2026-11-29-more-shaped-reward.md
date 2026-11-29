---
type: experiment
status: running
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

1. Gap width as q (`python/namo/planners/opening/gap_width.py`). D(c) = min over obstacle boxes of max(|lx| - hx, |ly| - hy) at each cell centre of the wavefront grid, the box-frame distance the wavefront's rotated-box inflation tests (`goal_tolerance_utils.hpp:16-45`, `wavefront_grid.cpp:66-95`). The bottleneck b is the largest t at which one 8-connected component of {D > t} holds a robot-region cell and a goal-sample cell. q = clamp(b / r, 0, 1), r = robot half-extent + tier-1 margin. No simulator call; about 6 ms per state.
2. Gate (`scripts/rl_loop/validate_gap_width.py`), 40 episodes per tier from `pure2push_v3_search_eval.json` (tiers from `pure2push_gt_divisions_v3_search_eval.json`), seed 20261129, config `config/margin_5mm/namo_config_complete_skill15_car_1x.yaml` (the margin the set was built at). Every first push on the labelled object from s0, then second pushes until one opens; setup, fail and open come from this live sweep. No-op pushes are dropped. Pass bar, fixed before results: AUC of q after the push, setup vs fail, at least 0.70 over all tiers, and q = 1 on at least 90% of opening second pushes and at most 10% of non-opening ones. Review of the design and code by Fable 5.2 at high effort.
3. If the gate passes: a flag in the port that puts gap width in `push_result` (collection and MORE's deploy search), with a test that the old flag reproduces existing rows; a MORE collection on the faithful card's room order; H5, PushNet seeds 1-3 with MORE's recipe; eval on the 600 frozen problems with MORE as written, the verifier stop and the network alone. The collection budget is open: the user called equal simulator calls weak.

## Run

## Result
