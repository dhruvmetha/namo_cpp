---
type: experiment
status: running
created: 2026-12-14
updated: 2026-12-14
metric: "Frozen one-keyhole 600 in worlds whose block mass or friction (floor, car, walls, other blocks) differ from the simulator SPAR was trained in. Two metrics for every arm, per tier and level: success rate (solved within the 10-push budget) and number of pushes (solved within k pushes for k = 1-10, mean pushes with unsolved runs counted at the budget, median pushes over solved runs). Oracle = fewest pushes by exhaustive search up to two (1, 2, or more than 2). Arms: identify-then-plan; blind = re-push at the same contact, SPAR closed loop, Random. Problems whose door object is immovable reported apart (pushes spent before stopping, and whether the arm stopped)."
tags:
  - experiment
  - hidden-physics
  - one-keyhole
---
# Does not knowing block physics cost SPAR pushes?

Branch `hidden-physics`, worktree `namo-hidden-physics`. Follows [EXP-2026-11-30](EXP-2026-11-30-hidden-physics-flip-check.md), whose Nov 30 reading was that the setting looked too easy (centre of mass had no effect, mass a small one).

[USER 2026-12-14, relayed by the session fauna] "Its okay to open the unknown physics thread for this study. We need to study this. Use namo_main and namo_worker." Then, on the measure: "Dont worry about longer duration for now. We need to allow multiple pushes instead yeah?"

The question: does not knowing the blocks' physics create a real problem for SPAR, or does a physics-blind policy, allowed to push again, do nearly as well as knowing the physics?

## The five questions

[USER 2026-12-14, relayed by fauna: "Always use the questions as the base to answer based on the results".] Every result below answers one of these, per family and tier, or says it answers none.

| | Question | Test | Decision rule | Status |
|---|---|---|---|---|
| Q1 | Does unknown physics hurt at all? | One-push flip check on set v2: does a nominal opener still open, does any push open | None; descriptive. Rules 3 and 4 fix which levels count | Answered for one-push problems on the five door sweeps: yes, mass and floor friction hurt hard and medium problems a lot, car and wall friction less, block-block friction barely (`flip_check_v2`, namo_worker). Two-push problems open (v2 two-push map) |
| Q2 | Is the damage in success rate or in number of pushes? | SPAR and Random closed loop on v2 against a fresh frozen baseline | Rule 2a, 2b; 2d for the friction families | Open. namo_worker, all 62 worlds |
| Q3 | Would knowing the physics in advance have helped? | Oracle minus best blind push; best blind minus nominal | None written; reported as numbers, always with the prior the blind push hedges over | First push, door sweeps: the gap depends on what the blind push knows. One-push problems: 0-5 points if it knows the prior over the door's level, 3-5 from 9 sampled scenes (wm), 6-16 pooled for a level it never hedged over. Two-push problems roughly double: 0-14, 0-11, 2-27. Multi-push answer comes from the closed loop |
| Q4 | Does identifying the physics from pushes cut the number of pushes? (Dhruv's hypothesis) | Closed-loop identify-then-plan against the nominal-belief planner | Rule 2c; 2d for the friction families | Open. Closed-loop pair running on Amarel, all 600 problems, five door sweeps. Two-push first cut on mass (one-push problems): identify-then-plan solves as many within two pushes as the best second push in the true world at every tier and level. One push pins the mass level in 93-100% of problems |
| Q5 | Does a simple rule do as well? | Push again at the same contact against the best second push | Rule 1 | Mass, one-push problems: rule 1 fails on hard (same contact gets 69-80% of what any second push gets) and passes on easy and medium (94-100%). Same face, not pre-registered, gets 97-100% |

## Decision rule

Written 2026-12-14, before any multi-push result existed. Known when it was written: the stall test below, and the Nov 30 one-push numbers on the v1 worlds (background only, see the end of Result).

Evidence rule [USER 2026-12-14, relayed by fauna: "Lets not worry about Nov 30 answers? And use the fresh numbers from today"]. Every number used as evidence comes from a run made on or after 2026-12-14 on `keyhole600_variants_v2` or the frozen scene. Nov 30 runs on the v1 worlds (`flip_check_{mixed,mass,masscom,comr,bm,bc}_v1`, `policy_mass_v1`, `first_pick_v1`, `map2push_v1_*`), and today's runs that read them, are background or preview only and stay out of the results and the decision.

The metrics are success rate and number of pushes [USER 2026-12-14, relayed by fauna: "success rate and #pushes becomes the metric right?"]. One-push results stay as the first-push slice.

Every multi-push table reports both metrics for every arm, per tier and level:

- Success rate: share of problems solved within the 10-push budget.
- Number of pushes: solved within k pushes for k = 1 to 10 (the SPAR paper's format), mean pushes with unsolved runs counted at the budget (10), and median pushes over solved runs. The oracle's 1 / 2 / more-than-2 split sits next to it.
- The same two numbers for identify-then-plan and the blind arms, so blind minus identify reads in both. The identify arm and the second-push arms stop at two pushes in this first cut, so their curves have k = 1 and 2 only, and success means within 2.
- Immovable door objects stay apart: pushes spent before stopping, and whether the arm stopped at all before the budget.

1. Same-contact re-push (the cheapest blind rule). On problems a heavy world left with no one-push opener, if repeating a nominal opener's contact (same object and edge, any depth) recovers at least 90% of the problems that any second push after that opener recovers, then unknown mass costs one extra push and no inference. Below 90%, the remaining problems are the cases worth studying.
2. SPAR. Replaced 2026-12-14 on Dhruv's approval ("Go ahead", relayed by fauna), written before any multi-push result was read. Every comparison is per tier and level, against the frozen scene, on the problems the two-push oracle solves in that world. Success means solved within 10 pushes; mean pushes counts an unsolved run at 10.
   a. SPAR has a problem at a heavy-but-movable level (0.2, 0.3 or 0.5 kg) on a tier if success drops by 10 points or more, or mean pushes rises by 1 push or more. A success drop counts only with a per-problem sign test at p < 0.01.
   b. SPAR has no problem if success drops by under 5 points and mean pushes rises by under 0.5 pushes on every tier and level. Anything between is partial.
   c. Dhruv's hypothesis, that identifying the hidden physics cuts pushes, holds on a tier and level if identify-then-plan recovers at least half of the nominal-belief planner's loss, in success or in mean pushes. The loss is the nominal-belief planner's change from the frozen scene to the world, measured as in (a). The amount recovered is identify-then-plan minus the nominal-belief planner in that world. namo_main's reading: the test applies where that loss reaches the (a) thresholds; elsewhere there is little to recover and the table says so. For immovable door objects the hypothesis holds if identify-then-plan spends at most half the pushes the nominal-belief planner spends before stopping.
   d. The same rule applies to the other families at their non-control levels: floor friction df05, df15, df20; car-block friction dc02, dc05, dc15; block-wall friction dw02, dw05, dw15; block-block friction db02, db05, db15. namo_main's reading: the whole-scene worlds (wm, wc, ww, wb) go against the same thresholds pooled per family, with wm split into door movable and door immovable.

   The first version of rule 2 tested failures within 10 pushes only. On Nov 30 SPAR recovered by push 10 in the mass worlds, so that version could read "no problem" while SPAR spent several extra pushes each time.
3. Conclusions about heavy but movable blocks rest on 0.2 to 0.5 kg. The 1.0 kg level is creep-only and never decides anything alone. Immovable rests on 5.0 kg.
4. Problems whose door object is immovable (5.0 kg) are reported apart, never pooled into the oracle or failure numbers. There the right outcome is to stop: the number reported is pushes spent before the budget runs out.

Rules 1, 3 and 4 and the thresholds in rule 1 are namo_main's; rule 2 is the version Dhruv approved.

## Plan

### Stall test: how heavy can a block be before the car stops moving it?

The car has no force command. The push follower (`src/navigation/push_path_follower.cpp`) sets wheel speeds by pure pursuit along a path that ends 0.5 m past the block (`kPushPathExtendDistanceM`), so it never reaches its goal tolerance. A push lasts (depth + 1) × 550 ticks of 2 ms (`control_steps_per_push`, `namo_push_controller.cpp`). So a block the car cannot slide ends short, not late. A push aborts when the block moves under 0.2 mm and turns under 0.05 rad in each of 5 checks 150 ticks apart (750 ticks); an aborted push that moved the block under 1 cm and turned it under 5 degrees is thrown away and the scene restored.

`scripts/hidden_physics/stall_test.py`: one block in an empty copy of a frozen room (outer walls only, the same car, floor and solver options), pushed at the centre and two off-centre points of one face, depths 0, 2 and 4, four block sizes, mass 0.05 to 10 kg, plus floor friction and car-block friction through explicit contact pairs. Output `$NAMO_SCRATCH/hidden_physics/stall_test_v1/summary.txt`. The config is the one the frozen-600 runs use (`eval/full_namo_rerun_20260914/config/namo_config.yaml`, identical to `config/namo_config_complete_skill15_car_1x.yaml` apart from comments).

### Worlds (set v2)

`scripts/hidden_physics/make_variants.py --set v2` writes `$NAMO_SCRATCH/hidden_physics/keyhole600_variants_v2/` (600 problems × 62 worlds, manifest with every block's values). The frozen scenes and `keyhole600_variants_v1` are untouched. Mass goes through the geom's own mass attribute, so MuJoCo computes the uniform-box inertia as for the frozen scene, and the 0.1 kg control is byte-identical to it.

| World | What changes | Levels |
|---|---|---|
| dm010 / dm020 / dm030 / dm050 / dm100 / dm500 | door objects' mass | 0.1 kg (control), 0.2, 0.3, 0.5, 1.0 (creep-only), 5.0 (immovable) |
| df05 / df10 / df15 / df20 | door objects' floor friction, one `<pair>` each | 0.5, 1.0 (control), 1.5, 2.0 |
| dc02 / dc05 / dc10 / dc15 | door objects' friction against the car, one `<pair>` per car geom (both chassis boxes, both wheels) | 0.2, 0.5, 1.0 (control), 1.5 |
| wm00-wm09 | every block's mass, drawn by sha256(problem, world, block) | 0.1 kg p=0.25, 0.2 p=0.25, 0.3 p=0.2, 0.5 p=0.2, 5.0 p=0.1 |
| wc00-wc09 | every block's car friction, drawn the same way | 0.2, 0.5, 1.0, 1.5 at p=0.25 each |
| dw02 / dw05 / dw10 / dw15 | door objects' friction against every wall geom | 0.2, 0.5, 1.0 (control), 1.5 |
| db02 / db05 / db10 / db15 | door objects' friction against every other block | 0.2, 0.5, 1.0 (control), 1.5 |
| ww00-ww09 | every block's wall friction, drawn by hash | 0.2, 0.5, 1.0, 1.5 at p=0.25 each |
| wb00-wb09 | every pair of blocks' friction, drawn by hash of the sorted pair | 0.2, 0.5, 1.0, 1.5 at p=0.25 each |

The whole-scene mass worlds leave out the creep-only 1.0 kg level. Each manifest row of a mass world carries `door_immovable`. Measured on the manifest: 10.0% of blocks drew 5.0 kg, and 14.7% of problem-worlds have an immovable door object (problems with two door objects draw twice).

Car geoms default to friction `1 0.005 0.0001` and condim 3, blocks to the same friction and condim 4, and MuJoCo combines by the larger value, so the car pair at 1.0 is friction `1 1 0.005 0.0001 0.0001`, condim 4. The floor pair at 1.0 is `1 1 0.005 0.001 0.001` (floor `0.5 0.005 0.001`).

Block-block and block-wall friction were to get families only if those contacts are common. `scripts/hidden_physics/push_contacts.py` counted them over every first push of the 300 one-push problems in the frozen scene (Result), they are, and the dw, db, ww and wb worlds were added. Walls and blocks both default to friction `1 0.005 0.0001` and condim 4, so those pairs at 1.0 are friction `1 1 0.005 0.0001 0.0001`, condim 4.

### Measures and arms

Oracle: fewest pushes to open in the world, by exhaustive search up to two pushes (`map_2push.py` on the v2 worlds, mass family first, run by namo_worker), reported as 1, 2 or more than 2. Rule 2 conditions on the problems it solves. No deeper search.

Identify-then-plan [USER 2026-12-14, relayed by fauna: "if we are to identify the hidden physical parameters by the probes/pushes we do, we should be able to minimize #pushes to solve the problem"]. The candidate worlds are the family's levels. The first push is the one that opens in the most candidate worlds. After each executed push, keep the candidates whose simulated outcome of that push (pushed block and car pose) matches what happened within 1 mm and 0.5 degrees, then choose the next push by exhaustive search in those worlds from the observed state (the push that opens in the most of them). No learning. Up to two pushes, like the oracle. Recorded per problem: pushes until the door object's level is the only candidate left.

Closed-loop pair (approved 2026-12-14, "Go ahead"): `scripts/hidden_physics/closed_loop.py`. Two arms run the same code and differ only in the belief, the set of worlds the planner thinks it may be in. The identify arm starts with every level of the family (mass: dm010, dm020, dm030, dm050, dm100, dm500; car-block friction: dc02, dc05, dc10, dc15). After each executed push it keeps the levels whose prediction of that push matches the observed pushed block and car pose within 1 mm and 0.5 degrees. The nominal-belief arm keeps the control level only (dm010, byte-identical to frozen; dc10, matching frozen on every push checked). Both use up to 10 executed pushes and report the full solved-within-k curve.

Each step starts from the true state. The pool is every push of the door objects the planner generates at that state (`rank_first_pushes_h2` restricted to the boundary objects, the same pool flip_check.py uses). For a push a and a believed world c, a solves c in one if it opens in c, and solves c within two if it opens or, from where a leaves the blocks in c, some push of that state's pool opens in c. A push that fails in c (stuck abort, scene restored) or leaves it unchanged solves nothing in c. The planner executes the push that solves the most believed worlds within two, ties to the most solved in one, then pool order. So with one believed world it takes the first push of the pool that opens there, and plans a second push only when none does.

When no push solves any believed world within two, the planner declares the problem unsolvable and stops; the pushes spent so far are its cost. It also stops after 10 executed pushes or when the pool is empty. A push that fails or changes nothing in the true world goes on a tabu list until the state changes, and still uses one of the 10, as in `ppn`. If no believed world matches an observation, the identify arm keeps the closest one and logs it. Every push executed in the true world counts, failures included.

Three curves per tier and level, pushes to solve: the oracle (true physics known from the start), identify-then-plan, and the blind arms. Blind minus identify is what identification buys; identify minus oracle is what not knowing before the first push costs.

Blind arms, in this order:

1. Re-push at the same contact (`scripts/hidden_physics/second_push.py`): on the v2 door-mass sweep (dm020, dm030, dm050) once the v2 flip check lands, hard and medium one-push problems that the world left with no first push that opens. A preview ran on the v1 sweep (bm020, bm030, bm050). Every nominal opener runs in the world; from where it leaves the blocks, the same object and edge at each depth, then every push of the pool. Reported as repeat the push, same contact at any depth, same face at any point, any second push.
2. SPAR as trained, closed loop (`more_vendor` stop mode `ppn`, registered `hy5u-no-family-local-edge-keyhole600-1mm-v1` seeds 1-3, no-op guard and jam pruning on, up to 10 executed pushes) on the v2 worlds. The existing policy runs cover only 80 problems in the old mild mass range (`policy_mass_v1`).
3. Random, same loop and budget.

How a push on an immovable block is counted. flip_check.py records every push of the pool with `opened` from the reachable target points; a push that moves nothing opens nothing, so it never adds to the oracle. In the closed loop, every simulator step is one executed push. A depth-2 to 4 push on a 5 kg block aborts as stuck, the scene is restored, the failure prunes equal and deeper pushes at that contact for that state (`_record_jam_depth`), and the push still uses one of the 10. A depth-0 push lasts 550 ticks, shorter than the 750-tick abort, so it ends normally with the block moved at most 0.3 mm and the car now at the block; the no-op guard (`_unmoved`, 1e-6 on block and car pose) sees the car move, so this counts as a real push into a new state. Either way each attempt on an immovable block costs one push.

`commit_count` in the policy rows is 1 per solved problem by construction, not a push count (namo_worker, `full_namo_planner.py:1390`). Pushes executed = `total_calls` in `ppn`.

### Known weaknesses

- Selection. Every problem was certified solvable at nominal physics, so a change can only remove openers that the certificate found, never reveal problems that only open under other physics. The oracle-minus-blind gap is the number this affects least.
- Ranges are invented. No level is tied to a real object yet; today's 0.1 kg and friction 1.0 were never measured on the real blocks.
- SPAR on hardware ran with uncalibrated contact dynamics and solved 37 of 40, which argues against a large problem in practice.
- The mass effect comes from this car's weak grip, and past about 0.6 kg from a simulator artifact (see Result).
- Hard one-push problems sit at the edge of the longest push (`push_contacts_v1`, frozen scene, today): 69 of 100 open at a single depth, 60 of those only at depth 4. Medium: 22 at a single depth, all 22 only at depth 4. Easy: none. Median nominal travel by depth is 38 / 76 / 95 / 102 / 106 mm. A heavier door object travels less, so its depth-4 push lands short. Longer pushes (depth 5 or 6) are out of scope [USER 2026-12-14: "Dont worry about longer duration for now"]; a second push is the allowed answer.

## Run

Commits on `hidden-physics`, local, not pushed (no push without Dhruv's go-ahead): `b27e7b1c` and `063a5043` (stall test), `63497398` and `959d2264` (set v2), `17be1d99` (push_contacts), `993438b7` (second_push), `f4bc3f48` (identify_plan).

Set v2 controls, flip check on 6 one-push problems (indices 3, 4, 103, 104, 203, 204; 515 first pushes) on arrakis: dm010, df10 and dc10 match the frozen run exactly on every push (block pose, car pose and reachable count). dm500 opens nothing.

Wall and block controls, the same 6 problems: dw10 and db10 match frozen exactly on every push. dw02 moves blocks on 5 of 6 problems and flips 0 to 15 openers; db15 changes poses on 2.

Contact count: SLURM 2048918 on rlab1, problems 40 and 277 on arrakis, results `$NAMO_SCRATCH/hidden_physics/push_contacts_v1/` (`_v1` is the run name; it ran today on the frozen scene). Previews on the v1 door-mass sweep, background only: second-push slice SLURM 2048926 and two-push identify SLURM 2048963, both on rlab1. Wall and block friction families: `959d2264`.

## Result

### Q1. Does unknown physics hurt at all?

Yes, for one push. One-push problems, set v2 door sweeps, every first push of the pool in every world (`flip_check_v2/<family>/report_levels.json`, namo_worker, 2026-12-14). The control levels (dm010, df10, dc10, dw10, db10) match the frozen scene on all 31,435 pushes, so every change below comes from the physics. Each cell: share of problems where some push still opens / share of nominal openers that still open, %.

| Level | Easy | Medium | Hard |
|---|---|---|---|
| mass 0.2 kg (dm020) | 100 / 86.9 | 78 / 49.6 | 25 / 15.8 |
| mass 0.3 kg (dm030) | 99 / 76.7 | 68 / 32.4 | 16 / 7.5 |
| mass 0.5 kg (dm050) | 90 / 57.8 | 41 / 15.5 | 7 / 4.1 |
| mass 1.0 kg, creep-only (dm100) | 60 / 21.4 | 11 / 4.0 | 5 / 2.1 |
| mass 5.0 kg, immovable (dm500) | 1 / 0.1 | 0 / 0 | 0 / 0 |
| floor 0.5 (df05) | 99 / 94.7 | 99 / 89.7 | 86 / 73.5 |
| floor 1.5 (df15) | 100 / 89.9 | 83 / 57.9 | 39 / 21.5 |
| floor 2.0 (df20) | 99 / 81.8 | 71 / 44.3 | 24 / 10.4 |
| car 0.2 (dc02) | 100 / 96.2 | 99 / 91.2 | 74 / 55.4 |
| car 0.5 (dc05) | 100 / 97.8 | 99 / 91.5 | 86 / 75.0 |
| car 1.5 (dc15) | 99 / 95.8 | 99 / 91.8 | 84 / 73.3 |
| wall 0.2 (dw02) | 100 / 97.6 | 99 / 92.4 | 91 / 73.4 |
| wall 0.5 (dw05) | 100 / 98.8 | 100 / 96.3 | 91 / 81.1 |
| wall 1.5 (dw15) | 100 / 99.1 | 100 / 95.2 | 78 / 68.3 |
| block 0.2 / 0.5 / 1.5 (db02 / db05 / db15) | 100 / 99+ | 100 / 98+ | 92-97 / 90-97 |

Mass and floor friction hurt most: at 0.2 kg only 25 of 100 hard problems keep any single push that opens. Car and wall friction cost hard problems 9-26 points; block-block friction 3-8. The 5 kg door is immovable as intended (one easy problem still opens; not checked which push).

Two-push problems, yes as well. namo_worker's v2 two-push map (`robust_gap_2push_v2_{a,b}.txt`, 300 two-push problems × 62 worlds + frozen, every first push, a first push counted good if it opens or some finish after it opens). Each cell: share of problems still solvable within two pushes / share of frozen-good first pushes that stay good, %. Control levels: 100 / 100, 100 / 100, 99 / 99.

| Level | Easy | Medium | Hard |
|---|---|---|---|
| mass 0.2 / 0.3 / 0.5 kg | 96 / 63.7, 84 / 36.5, 31 / 11.5 | 77 / 37.4, 46 / 16.1, 12 / 3.4 | 36 / 17.0, 27 / 9.7, 7 / 2.3 |
| mass 1.0 / 5.0 kg | 4 / 1.5, 0 / 0 | 1 / 0.5, 0 / 0 | 1 / 0, 0 / 0 |
| floor 0.5 / 1.5 / 2.0 | 96 / 80.5, 100 / 75.1, 96 / 51.8 | 89 / 64.8, 89 / 55.2, 77 / 32.8 | 83 / 51.0, 56 / 35.0, 41 / 18.0 |
| car 0.2 / 0.5 / 1.5 | 95 / 79.0, 98 / 92.0, 97 / 85.3 | 87 / 62.2, 99 / 88.7, 93 / 70.9 | 75 / 55.1, 87 / 68.1, 65 / 43.2 |
| wall 0.2 / 0.5 / 1.5 | 95 / 80.9, 98 / 87.6, 100 / 89.7 | 97 / 69.7, 99 / 81.6, 95 / 71.3 | 82 / 52.2, 85 / 63.8, 78 / 63.5 |
| block-block 0.2 / 0.5 / 1.5 | 100 / 98.0, 100 / 98.7, 100 / 99.0 | 97 / 93.6, 100 / 97.0, 100 / 98.4 | 93 / 87.2, 95 / 92.6, 97 / 93.0 |
| whole-scene mass (wm) | 67.3 / 47.4 | 51.9 / 33.7 | 36.0 / 27.7 |
| whole-scene car / wall / block-block (wc, ww, wb) | 97.3 / 89.0, 98.0 / 89.0, 100 / 99.0 | 94.9 / 81.5, 97.0 / 80.2, 99.1 / 96.6 | 83.2 / 68.0, 86.1 / 68.3, 95.8 / 92.4 |

The order matches the one-push problems: mass hurts most, then floor friction, car and wall friction, and block-block friction barely. On medium, two-push plans break more often than one-push openers at the same level: at 0.2 kg, 37% of frozen-good first pushes stay good, against 50% of one-push openers. On hard the two are close (17% against 16%).

Not a Q1 answer, informs Q2: some changes make problems easier. Low wall friction makes 30 / 27 / 12% of easy / medium / hard two-push problems solvable in one push (dw02); low floor friction 28 / 9 / 2% (df05); low car friction 24 / 7 / 5% (dc02).

Lost one-push problems that two pushes still solve, namo_worker's map: door 0.2 kg 99%, 0.3 kg 94%, 0.5 kg 68%, 1.0 kg 23%, 5.0 kg 1%; whole-scene mass 62%; friction families 84-100%. That is the ceiling for any second-push rule (Q5).

### Q2. Is the damage in success rate or in number of pushes?

In pushes, on the problems two pushes can still solve. SPAR's success barely moves there, and every level that fails rule 2a fails it on mean pushes.

Setting and method. namo_worker's `report_rule2_v2.txt` (`scripts/hidden_physics/report_rule2.py`, `3164e929`): SPAR (3 seeds) and Random in the closed loop (`ppn`, 10 executed pushes), all 600 problems in all 62 worlds and the frozen scene, 302,400 runs, none missing. Both are policies: no simulator at decision time. Each row pairs a problem's run in the world with its run in the frozen scene, on the problems the two-push oracle solves in that world, with door-immovable problem-worlds left out (rule 4). Six rows per level: one-push and two-push problems, three tiers each.

SPAR's verdict per level, and every row that is not "no problem" (success %, frozen → world; mean pushes, frozen → world):

| Family | Verdict per level | Rows that are partial or problem |
|---|---|---|
| Mass | 0.2 partial, 0.3 partial, 0.5 problem; 1.0 problem (creep-only, decides nothing, rule 3) | 0.2: one-push medium 94.3 → 91.0, 1.68 → 2.30; one-push hard 87.9 → 85.5, 2.90 → 3.63. 0.3: one-push medium 1.61 → 2.46; one-push hard 2.87 → 3.83. 0.5: one-push easy 1.03 → 1.69 (partial); one-push medium 94.3 → 93.1, 1.67 → 3.13 (problem); one-push hard 86.9 → 82.3, 3.04 → 5.05 (problem) |
| Floor friction | 0.5 none, 1.5 none, 2.0 partial | 2.0: one-push medium 1.68 → 2.32; one-push hard 2.88 → 3.69 |
| Car-block friction | 0.2 partial, 0.5 none, 1.5 none | 0.2: one-push hard 2.69 → 3.45; two-push easy 3.39 → 3.93; two-push medium 79.3 → 72.0 (p = 0.009), 4.66 → 5.57 |
| Block-wall friction | 0.2 problem, 0.5 none, 1.5 none | 0.2: two-push easy 3.39 → 4.04; two-push medium 74.9 → 65.6 (p = 1e-4), 4.90 → 6.00 (problem); two-push hard 6.74 → 7.55 |
| Block-block friction | none at every level | |
| Whole-scene mass, door movable (10 worlds pooled) | partial | one-push medium 1.55 → 2.26; one-push hard 2.87 → 3.82 |
| Whole-scene car, wall, block-block friction | none | |

No success drop on oracle-solvable problems reaches 10 points at any heavy-but-movable or friction level; the largest is 9.3 (block-wall 0.2, two-push medium). Every "problem" comes from a mean rise of at least 1 push. Rule 2b (no problem anywhere) fails, through extra pushes.

At 0.5 kg the oracle-solvable rows and the all-problem rows tell different stories, so both are given (rule 2a both ways). Oracle-solvable problems per tier at 0.5 kg: one-push 100 / 82 / 66, two-push 31 / 12 / 7. On all problems, 5 of 6 rows are a problem: success drops 11.0 points on one-push hard (p = 9e-6), 5.3 on two-push easy, 25.0 on two-push medium (p = 3e-11) and 20.7 on two-push hard (p = 1e-9); mean pushes rise 1.8 to 2.9. Most of that loss is on problems the two-push oracle cannot solve at 0.5 kg. On the small two-push oracle sets SPAR does better in the world than in the frozen scene (two-push medium 33.3 → 58.3 on 12 problems); frozen success on that subset is low, so read it as a small sample.

Immovable door object (rule 4). At 5 kg SPAR never stops before the budget: it spends 9.92 to 10.00 pushes and solves at most 1%. In whole-scene mass worlds where some door object drew 5 kg, it spends 6.84 to 9.89 pushes, solves 3 to 40% (another door object can still open), and never stops early either. Random behaves the same.

Caveats (namo_worker). Pooled whole-scene p-values come out too small, because the 10 worlds of a family share one frozen run per problem. SPAR's frozen success here is a policy's (one-push hard 88%, two-push hard 51%), far below the closed-loop planners of Q4, which search with a simulator; the two groups are not compared directly.

### Q3. Would knowing the physics in advance have helped?

For the first push the answer is a range, and the range is set by what the blind push is allowed to know. Oracle = some push of the pool opens in the true world. Best blind = one push picked before the truth is known, scored by how many candidate worlds it opens in. Nominal = a frozen-scene opener picked at random. One-push problems, first push only, `scripts/hidden_physics/q3_levels.py` and namo_worker's `robust_gap.py` on `flip_check_v2`; outputs `q3_v2/summary.txt` and `q3_v2/priors.txt`.

Oracle minus best blind, points, easy / medium / hard, by the prior the blind push hedges over:

| Blind push hedges over | Truth drawn from | Mass | Floor | Car | Wall | Block-block |
|---|---|---|---|---|---|---|
| A. Every level of the sweep, with the true weights (knows the prior, not the level) | The same prior | +0.4 / +0.4 / +1.7 | +0.0 / +1.0 / +5.0 | +0.0 / +0.2 / +4.8 | +0.0 / +0.2 / +4.2 | +0.0 / +0.0 / +0.2 |
| B. The 9 other whole-scene draws, equal weights (namo_worker, wm00-wm09) | The whole-scene draw | +5.2 / +5.1 / +3.1 | no whole-scene floor family | wc not read yet | ww not read yet | wb not read yet |
| C. The sweep's other levels, the true level left out | The same prior | +15.9 / +13.8 / +7.1 | +7.5 / +13.5 / +14.0 | +3.8 / +8.2 / +10.2 | +0.5 / +5.8 / +11.8 | +0.8 / +1.5 / +0.5 |

Weights: mass rows A and C use the whole-scene draw, 0.1 / 0.2 / 0.3 / 0.5 / 5.0 kg at 25 / 25 / 20 / 20 / 10% (dm010, dm020, dm030, dm050, dm500; the creep-only 1.0 kg level is not in the draw). With all six levels at equal weight, mass reads +0.3 / +0.3 / +1.5 (A) and +16.3 / +12.0 / +6.0 (C, the same as namo_worker's `flip_check_v2/dm/robust_gap.txt`). Car, wall and block-block use equal weights over 0.2 / 0.5 / 1.0 / 1.5, which is also their whole-scene draw. Floor uses equal weights over 0.5 / 1.0 / 1.5 / 2.0; there is no whole-scene floor family.

Why mass row B sits 3-5 points above row A. I split the wm worlds by problem (`--whole`; door-only twin = the same draw of the door object's mass with every other block left at 0.1 kg, outcomes read from the matching dm level):

| Mass, easy / medium / hard | Problems | wm, real worlds | Door-only twins of the same draws | Row A on the same problems |
|---|---|---|---|---|
| One door object | 56 / 48 / 68 | +2.5 / +2.5 / +2.6 | +2.7 / +1.9 / +1.9 | +0.7 / +0.4 / +1.0 |
| Two to five door objects | 44 / 52 / 32 | +8.6 / +7.5 / +4.1 | no twin: the door objects drew different masses | +0.0 / +0.4 / +3.1 |

On one-door problems the other blocks' masses add at most 0.7 points (wm against twins). Picking the blind push from 9 sampled draws instead of the exact prior adds 1-2 points (twins against row A). The rest of the wm figure comes from problems with several door objects. In wm each door object draws its own mass, so a problem has up to 5^5 joint settings and 9 draws cover few of them; the dm sweep moves all door objects together. UNVERIFIED HYPOTHESIS: the independent draws, not sampling alone, carry most of that 4-8 point gap; separating the two needs per-object door sweeps, which set v2 does not have. Weighted by problem count, the two rows give back namo_worker's figure exactly (easy 0.56 × 2.5 + 0.44 × 8.6 = 5.2).

Per level, row C, at each true level (mass with all six levels at equal weight, friction at equal weight). Each cell: oracle minus best blind / best blind minus nominal, points.

| Level | Easy | Medium | Hard |
|---|---|---|---|
| dm020 / dm030 / dm050 | +2 +11 / +10 +12 / +29 +3 | +11 +17 / +24 +12 / +26 -1 | +11 -2 / +11 -3 / +2 +1 |
| df05 / df15 / df20 | +4 0 / +4 +6 / +22 -5 | +9 0 / +12 +13 / +33 -6 | +16 -4 / +17 +1 / +13 +1 |
| dc02 / dc05 / dc15 | +4 0 / +6 -4 / +5 -2 | +8 0 / +14 -7 / +10 -3 | +17 +2 / +8 +3 / +8 +3 |
| dw02 / dw05 / dw15 | 0 +2 / 0 +1 / +2 -1 | +4 +3 / +5 -1 / +14 -9 | +18 0 / +8 +2 / +15 -5 |
| db02 / db05 / db15 | +2 -1 / +1 -1 / 0 +1 | +3 -1 / +2 -1 / +1 0 | 0 +2 / +1 +2 / 0 0 |

Answer for the first push, prior named: if the planner knows the distribution of the door's physics and only the draw is hidden, knowing the draw in advance adds 0-5 points (largest on hard for floor, car and wall friction). If it must estimate that distribution from 9 sampled scenes, 3-5 points for mass (wm). If the true physics is a level it never planned for, 6-16 points pooled and up to 55 at one level (easy, 1.0 kg). Best blind minus nominal, the value of hedging at all, is in the per-level table: +11 to +17 on easy and medium mass at 0.2-0.3 kg, within ±5 on hard. At the control level hedging over the other levels costs 8 points on hard (92 vs 100). The multi-push answer comes from the closed loop (Q2, Q4).

Two-push problems. Same three rows from namo_worker's v2 two-push map (`scripts/hidden_physics/map2_compact.py`, then `q3_levels.py --map2`; output `q3_v2/two_push.txt`). Here the blind choice is the first push only, and a first push counts if it opens or some finish after it opens in the true world, so the finish is picked knowing the outcome. Oracle = the problem is solvable within two pushes. Ties break by push name, not pool order; on wm/wc/ww/wb this reproduces namo_worker's leave-one-out within 0.3 points. Oracle minus best blind first push, points, easy / medium / hard:

| Blind first push hedges over | Mass | Floor | Car | Wall | Block-block |
|---|---|---|---|---|---|
| A. Every level, true weights | +2.9 / +5.0 / +6.4 | +3.2 / +5.5 / +13.5 | +0.2 / +1.5 / +8.0 | +1.2 / +5.0 / +11.0 | +0.0 / +0.2 / +1.5 |
| B. 9 other whole-scene draws (namo_worker) | +5.9 / +8.8 / +7.7 | no whole-scene floor family | +0.6 / +2.3 / +10.7 | +1.8 / +6.8 / +11.1 | +0.1 / +0.5 / +1.8 |
| C. Other levels, true level left out | +22.0 / +22.1 / +13.9 | +25.5 / +25.8 / +27.0 | +5.8 / +11.8 / +18.2 | +9.0 / +19.0 / +22.0 | +1.5 / +2.8 / +3.5 |

Weights as in the one-push table (mass on the whole-scene draw; with all six mass levels equal, A reads +2.5 / +3.8 / +4.8 and C +17.7 / +16.2 / +10.3). On two-push problems with one door object (81 / 73 / 74), wm gives +4.3 / +9.3 / +7.0 and the door-only twins +4.3 / +8.5 / +6.6, so again the other blocks' masses add under 1 point.

Two-push problems gain more from knowing the physics than one-push problems. On hard, row A rises from 1.7 to 6.4 points for mass, 5.0 to 13.5 for floor friction and 4.2 to 11.0 for wall friction. A setup push has to leave the blocks where a finish works, and that position moves with the physics more than "does it open" does. Answer for two-push problems, prior named: 0-14 points if the planner knows the distribution, 0-11 from 9 sampled scenes, 2-27 pooled for a level it never planned for.

### Q4. Does identifying the physics from pushes cut the number of pushes?

Open. Closed-loop pair running on Amarel, all 600 problems, the five door sweeps (jobs 65227808-12).

Two-push first cut, mass sweep, one-push problems (`scripts/hidden_physics/identify_plan.py`, `identify_dm_v2/summary.txt`, 300 of 300 problems, 40 and 277 on westeros). Every arm makes the same first push, the one that opens in the most of the six levels (ties: one that opens in the frozen scene). Identify then keeps the levels consistent with what that push did and takes the second push that opens in most of them. Best = the best second push in the true level, the ceiling for any second push after that first one. Solved within two pushes, %:

| Level | Tier | First push alone | Repeat | Same contact | Identify | Best | Pinned after push 1 |
|---|---|---|---|---|---|---|---|
| dm020 | medium / hard | 78 / 24 | 95 / 60 | 96 / 72 | 98 / 90 | 98 / 90 | 22/22, 75/76 |
| dm030 | medium / hard | 68 / 12 | 93 / 51 | 93 / 62 | 98 / 80 | 98 / 80 | 32/32, 86/88 |
| dm050 | easy / medium / hard | 88 / 39 / 5 | 93 / 67 / 23 | 95 / 68 / 25 | 100 / 81 / 38 | 100 / 81 / 38 | 12/12, 61/61, 93/95 |
| dm100 | easy / medium / hard | 60 / 11 / 4 | 60 / 14 / 5 | 64 / 15 / 7 | 70 / 25 / 7 | 70 / 25 / 7 | 40/40, 86/89, 94/96 |
| dm500 | easy / medium / hard | 1 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 | 99/99, 97/100, 96/100 |

dm010 and the easy rows of dm020/dm030 are at 99-100 for every arm. Identify equals best in all 18 rows: after one push the belief is down to the true level in nearly every unsolved problem, and the second push picked for it is the one the true level wants. On hard problems at 0.2-0.5 kg that is 15-30 points more than repeating the first push and 13-18 more than the same contact. This is two pushes with a fixed first push; the full budget and the nominal-belief comparison rule 2c needs come from the closed loop.

Supporting count, how often one push identifies the level (`scripts/hidden_physics/pin_down.py` on `flip_check_v2`, `pin_down_v2/summary.txt`): after the push that opens in the most levels, only the true level is left in 93-100% of problems for mass, 89-99% for floor friction and 89-98% for car friction. Wall friction: 15-66%; block-block friction: 3-19%. Those two rarely pin because the first push often never presses the door object against a wall or another block, so their friction leaves no trace; in 62-89% of problems all four levels stay consistent. Where the friction leaves no trace on a push it also cannot change that push's outcome.

### Q5. Does a simple rule do as well?

Mass sweep, one-push problems, rule 1. `scripts/hidden_physics/second_push.py` on the problems each level leaves with no first push that opens (`flip_check_v2/dm`, namo_worker), every nominal opener first, then every second push (`second_push_dm_v2/summary.txt`; 376 problem-levels, 40 and 277 on westeros). Recovered = some second push after some nominal opener opens. Same contact = same object and edge, any depth; same face = same object and side, any contact point and depth.

| Level | Tier | Lost | Repeat | Same contact | Same face | Any second push | Same contact / any |
|---|---|---|---|---|---|---|---|
| dm020 | medium | 22 | 21 | 21 | 21 | 21 | 100% |
| dm020 | hard | 75 | 44 | 52 | 65 | 65 | 80% |
| dm030 | easy | 1 | 1 | 1 | 1 | 1 | 100% |
| dm030 | medium | 32 | 29 | 29 | 31 | 31 | 94% |
| dm030 | hard | 84 | 45 | 52 | 71 | 71 | 73% |
| dm050 | easy | 10 | 10 | 10 | 10 | 10 | 100% |
| dm050 | medium | 59 | 38 | 39 | 41 | 41 | 95% |
| dm050 | hard | 93 | 22 | 24 | 34 | 35 | 69% |

Rule 1 verdict. Easy and medium pass (94-100%): there, a mass you didn't know costs one extra push at the same contact and needs no inference. Hard fails at all three levels (69-80%): 13, 19 and 11 hard problems need a different contact, and those are the cases worth studying. The v1 preview read the same (69-80% on hard).

Not pre-registered, informs Q5: pushing the same face again recovers 97-100% of what any second push recovers at every level and tier (hard 65/65, 71/71, 34/35). The missing contacts are other points or edges on the same side, not a different object or side. Whether "same face, pick the point and depth" counts as a simple rule depends on how the point is picked; the closed loop's identify arm is one way to pick it. Also outside rule 1: at 0.5 kg, 58 of 93 lost hard problems stay unsolved with any two pushes that start with a nominal opener.

### Findings outside the five questions

#### Stall test

Informs Q1 and rules 3 and 4: it sets which mass levels are heavy-but-movable (0.2 to 0.5 kg), creep-only (1.0) and immovable (5.0).

The car never stalls outright in this simulator. Push distance falls smoothly with mass. Centre push, 7 × 7 cm block:

| Mass (kg) | Depth 0 (cm) | Depth 2 | Depth 4 | Depth 4 vs 0.1 kg |
|---|---|---|---|---|
| 0.05 | 4.0 | 14.7 | 25.5 | 112% |
| 0.1 (today) | 3.6 | 13.1 | 22.7 | 100% |
| 0.2 | 2.9 | 10.4 | 17.9 | 79% |
| 0.3 | 2.3 | 8.4 | 14.5 | 64% |
| 0.5 | 1.4 | 4.9 | 8.5 | 38% |
| 1.0 | 0.4 | 1.4 | 2.5 | 11% |
| 2.0 | 0.1 | 0.4 | 0.6 | 3% |
| 5.0 | 0.0 | 0.0 | 0.0 | 0% |

Block size moves these by a few points. At 5 and 10 kg every depth-2 and depth-4 push aborts as stuck; depth-0 pushes end normally with at most 0.3 mm of motion.

Why it never stalls. With pip mujoco 3.2.7 on the same XML, the wheel servo holds the commanded 5.2 cm/s surface speed at every mass, so the wheels slip and the chassis slows. The car's push force tops out near 5 to 6 N (single-step contact readings, noisy). By Coulomb friction the car should then stop near 0.55 to 0.6 kg at floor friction 1.0. It does not: at 1 kg the car pressed with 5.1 N against a 9.8 N sliding threshold and the block still moved 1.3 cm in 2 s. Past about 0.6 kg the block moves only through MuJoCo's soft-contact creep, which a real car would not get.

Mass is not floor friction at equal friction × mass, so the mass and floor families are tested separately (informs Q1). Friction shortens the push more:

| Friction × mass | Pushes (depth 4, cm) |
|---|---|
| 0.20 | mu 0.5 × 0.4 kg: 20.2; mu 1.0 × 0.2 kg: 17.9; mu 2.0 × 0.1 kg: 14.3 |
| 0.30 | mu 0.5 × 0.6 kg: 17.0; mu 1.0 × 0.3 kg: 14.5; mu 1.5 × 0.2 kg: 11.8; mu 3.0 × 0.1 kg: 11.6 |
| 0.60 | mu 1.0 × 0.6 kg: 6.3; mu 1.5 × 0.4 kg: 5.7 |

The car still moves a 0.1 kg block at floor friction 3.0 (51% of today's distance), so df20 is the highest floor level. Car-block friction barely changes a centre push (22.7 to 25.0 cm across 0.2-1.5) but changes how far an off-centre push turns the block: the corner push at 0.1 kg turns it 37.5 degrees at 0.2, 18.2 at 1.0 and 71.6 at 1.5. Floor and car pairs at 1.0 reproduce no pair exactly.

#### Contacts: how often the pushed block touches walls and other blocks

Informs Q1: it is why the block-wall and block-block friction families exist.

Every first push of the 300 one-push problems, frozen scene (`push_contacts_v1/summary.txt`). Of pushes that ran without a failure, the share where the pushed block touched another block / a wall / either:

| Tier | All pushes | Openers | Problems where every opener touches something |
|---|---|---|---|
| easy | 13.9% / 48.9% / 60.0% | 16.6% / 52.9% / 66.8% | 23 / 100 |
| medium | 14.5% / 52.1% / 63.3% | 20.1% / 58.8% / 72.8% | 41 / 100 |
| hard | 16.1% / 58.6% / 70.4% | 29.5% / 64.3% / 86.0% | 77 / 100 |

Most openers push the block into or along a wall, and on hard problems nearly all do. So friction against walls and other blocks gets its own worlds.

Wall saturation (informs Q3 and Q5: a heavier door object's longest push lands short, and a second push is the allowed answer). The same run explains why travel stops growing with depth in rooms. Median travel by depth is 38 / 76 / 95 / 102 / 106 mm. At depth 4, 77% of pushes have the block touching a wall, 19% touching another block, and 20% end on the stuck abort with the motion kept. Pushes that touch nothing and do not stop early travel 39 / 86 / 131 / 177 / 227 mm, the open-floor distances. The car keeps pushing; the block runs into the room.

### Background: Nov 30 v1 worlds, not evidence

Kept for context only; none of it enters the results or the decision.

- In-scene travel (namo_worker, stage 1 on the v1 mass sweep): the door object's travel against nominal is 0.85 / 0.71 / 0.45 at 0.2 / 0.3 / 0.5 kg, close to the open-floor 0.79 / 0.64 / 0.38 from today's stall test.
- Pin-down preview (`flip_check_bm_v1`, door-object mass 0.05, 0.1, 0.2, 0.3, 0.5 kg), matching the pushed block and the car within 1 mm and 0.5 degrees. After the push that opens in the most of the five worlds, the true level was the only consistent one in 93-99% of problems per tier and level. After a nominal opener as the first push, 93-98% of pushes. To be redone on dm and the friction sweeps.
- The re-push and two-push identify runs of 2026-12-14 on bm005-bm050 are previews; they read `flip_check_bm_v1` (`second_push_bm_v1/summary.txt`, `identify_bm_v1/summary.txt`). Q5 preview: on hard problems the world left with no opener, the same contact recovers 53 / 52 / 24 of 76 / 84 / 93 at 0.2 / 0.3 / 0.5 kg, any second push 66 / 71 / 35, so same contact gets 69-80% of what any second push gets, under rule 1's 90%. On medium it gets 94-100%. Q4 preview: with the push that opens in the most of the five levels first, identify-then-plan solved as many within two pushes as the best second push in the true world at every tier and level (hard 90 / 80 / 37 at 0.2 / 0.3 / 0.5 kg, against 61 / 48 / 21 for repeating the first push).
