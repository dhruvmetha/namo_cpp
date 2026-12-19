---
type: experiment
status: done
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
| Q2 | Is the damage in success rate or in number of pushes? | SPAR and Random closed loop on v2 against a fresh frozen baseline | Rule 2a, 2b; 2d for the friction families | Answered: in pushes. On problems the two-push oracle solves, SPAR's success drops at most 9.3 points at any heavy-but-movable or friction level; every rule 2a problem is a mean rise of a push or more (0.5 kg one-push medium and hard, block-wall 0.2 two-push medium). Rule 2b fails. On all problems at 0.5 kg, success drops too (11 to 25 points on four rows). namo_worker, all 62 worlds, 302,400 runs |
| Q3 | Would knowing the physics in advance have helped? | Oracle minus best blind push; best blind minus nominal | None written; reported as numbers, always with the prior the blind push hedges over | First push, door sweeps: the gap depends on what the blind push knows. One-push problems: 0-5 points if it knows the prior over the door's level, 3-5 from 9 sampled scenes (wm), 0.5-16 pooled for a level it never hedged over (under 2 for block-block). Two-push problems roughly double: 0-14, 0-11, 2-27. More than two pushes: measured only at the control level, where the nominal-belief planner knows the physics: 0-0.3 pushes on one-push problems, 0.1-0.5 pushes and up to 6 points on two-push hard (closed loop, Q4) |
| Q4 | Does identifying the physics from pushes cut the number of pushes? (Dhruv's hypothesis) | Closed-loop identify-then-plan against the nominal-belief planner | Rule 2c; 2d for the friction families | Answered, all 600 problems, five door sweeps and four whole-scene families. On problems the two-push oracle solves, rule 2c holds on every row where the nominal-belief planner's loss reaches 2a: 0.2-0.5 kg, every friction level, 5 kg, whole-scene car and wall friction. On all problems it fails on seven two-push rows (0.3 kg hard; 0.5 kg easy, medium, hard; car 1.5 hard; floor 2.0 hard; whole-scene car hard), all from problems that need three or more pushes, where identify's two-push lookahead gives up. Whole-scene mass, where no candidate matches the true world, fails once on oracle-solvable problems (two-push hard, door movable) and three times on all problems. At 5 kg identify stops after about one push; the nominal-belief planner spends 3.5 to 10 |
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

### Follow-up arms, approved 2026-12-15, written before any of their results

[USER 2026-12-15, relayed by fauna: "Finish up the pending runs"] Three runs, listed to Dhruv by fauna: (1) a planner that identifies and looks more than two pushes ahead, as a new arm, with the nominal-belief planner given the same lookahead as a matched control; (2) SPAR's own search mode, once with a nominal simulator and once with a simulator updated from the observed pushes; (3) the retry rule, same contact and same side, as a closed-loop policy over the full ten pushes. The approval covers these three runs and nothing else. The existing identify-then-plan and nominal-belief arms and their results stay as they are, so the two-push numbers above stay comparable. Every run uses set v2 worlds or the frozen scene, writes to new folders, keeps pushes at depths 0-4, and is scored as before: success within 10 executed pushes, solved within k pushes, mean pushes with unsolved runs at 10, median over solved runs, immovable door objects apart. Amarel is down for maintenance until 11:59 PM on 12/16, so smoke tests run on the CS machines; each arm is smoke-tested on about 20 problems before its full launch, and if the three runs together are estimated above about 15,000 core-hours the estimate goes to fauna before launch.

Run 1, namo_main: deep identify and deep nominal (Q4; searches with a believed simulator, group 2). `closed_loop.py --deep 10`, arms `identify_deep` and `nominal_deep`. Each is its two-push arm (identify-then-plan, the nominal-belief planner) with one change: where the two-push arm gives up because no push opens any believed level within two pushes, the deep arm searches further before giving up.

- Lookahead depth: as many pushes as the budget has left, 10 minus the pushes already executed, so at most 9. Chosen from the runs that motivated this arm: in all 80 runs at 0.3 and 0.5 kg where identify gave up on a problem the nominal-belief planner solved, identify had made one push, and the nominal-belief planner took 4 to 10 pushes (median 8). Its executed pushes are a plan in the true world, so the plans that exist there are long. A fixed depth of 3 (four pushes in all) would have reached at most the 2 runs it solved in 4 pushes; a fixed depth below the remaining budget would cut off plans the budget still allows.
- The search, run in each believed level separately: the two-push check has already simulated every push from the current state and every push after each of them, so layers 1 and 2 are complete. From layer 2 on it keeps a beam of the 10 best states and expands each with every push of its pool, one layer at a time, until some push opens in that level or the depth runs out. A state ranks by how many of the goal's target points the robot reaches there (the count the 20% open test uses), then by how far the door objects moved from the current state, then by generation order. Pushes that fail, or that leave every door object within 1 mm and 0.5 degrees of its parent, are dropped, and so are states within that tolerance of a state already kept. Beam width 10 keeps the deep layers at most as costly as the full second layer at the median pool of 70 pushes: 10 × 70 × 7 = 4,900 = 70².
- The arm takes the shortest plan found over the believed levels (ties to the level listed first) and executes it push by push. It keeps going while each executed push lands where that level predicted, within 1 mm and 0.5 degrees, and the level stays in the belief. On a mismatch, or when the plan runs out, it plans again from the observed state: the two-push rule first, the deep search only if that gives up. If no level yields a plan, the arm gives up.
- Until its first deep search each deep arm makes the same decisions as its two-push arm, so only the (problem, world) pairs where the two-push arm gave up are rerun: 3,258 identify pairs and 2,115 nominal-belief pairs over all nine families, control levels included. Every other pair takes the two-push arm's result unchanged. The smoke test reruns all pairs of its problems to check that those pairs reproduce the two-push results.

Change after the smoke test, 2026-12-15, before any full result of run 1. The smoke reran every pair of 12 mass problems on westeros with the code above (20 were planned; the rest were stopped once this showed). Where the two-push arm had not given up, 98 of 104 deep runs repeated the Amarel two-push run push for push and 6 did not. Where it had given up, 36 of 40 deep runs began with its pushes and 4 did not. Single simulations repeat exactly on westeros: a push replayed from the start state or a mid-episode state gives the same poses to 0.0000 mm in a fresh environment, after other pushes, and in a helper process, and push pools and reachable-point counts repeat too. Yet a whole run's decisions depend on what else ran earlier in the same process. Problem 537, true world 0.2 kg: the two-push nominal-belief run picks edge 11 depth 0 as its second push when the identify arm ran first in the process, on Amarel and on westeros, and edge 9 depth 0 when it runs alone on westeros, with 6 or 32 helpers. UNVERIFIED HYPOTHESIS: the mechanism; I have not found it. So the deep runs no longer rerun the two-push part. Each deep run replays its two-push arm's recorded run for that problem and true world (`closed_loop.py --replay-from`). It executes the recorded pushes in the true world, takes the recorded beliefs as they are, and plans from the point where the recording gave up, the deep search included. The deep arm then makes the recorded decisions up to the give-up by construction, so it differs from the two-push arm only from there on, which is the comparison run 1 is for. A recorded push missing from the pool on this machine ends the replay early; those runs are counted, and so are replayed pushes whose open or closed outcome differs from the recording. Every other pair keeps the two-push result, as before. The two-push results carry the same run-to-run variation: on a rerun, 6 of 104 pairs that had not given up ended or moved differently. The report states this beside every deep-arm delta. Run 1's simulations are estimated from the smoke at about 0.4 core-hours per rerun pair for mass and 2.6 for whole-scene mass. Whole-scene car simulates about 10 times slower per push than the other families, so the full run 1 goes to Amarel when it returns (after 11:59 PM on 12/16), where the two-push results also ran.

Measured cost and placement, 2026-12-15, from replay smokes on 4 to 20 problems per family (382 rerun pairs; every replay began with the recorded pushes and none lost a push): about 3,600 core-hours for run 1 as CS wall time times workers, an upper bound. Scaling simulations by the two-push runs' Amarel speeds gives 6,300, but that overstates whole-scene car, whose recorded Amarel speed (0.18 simulations per second per worker) is about 14 times below what the smoke measured. With runs 2 and 3 at about 2,000, the three runs stay under 15,000. So run 1 starts on the CS machines now (westeros, arrakis) instead of waiting for Amarel, and each output file records its machine. It stays on CS to the end (decided 2026-12-16): the whole-scene losses use the door sweep's control level from another unit, so moving pending problems to Amarel would put the machine into those losses, and at the measured pace run 1 finishes on CS at about the time run 2 does. Replay smoke outputs made with this code count as full-run outputs.

Pass rules for run 1:

- (1a) Rule 2c with the matched control: `identify_deep` against `nominal_deep`, the loss being `nominal_deep`'s change from the control level to the world, tested where it reaches the 2a thresholds, read on oracle-solvable problems and on all problems. Immovable door objects: `identify_deep` spends at most half the pushes `nominal_deep` spends.
- (1b) The horizon explanation. On the ten rows where identify failed rule 2c on all problems (0.3 kg two-push hard; 0.5 kg two-push easy, medium, hard; car-block 1.5 and floor 2.0 two-push hard; whole-scene car two-push hard; whole-scene mass with a movable door, one-push hard, two-push medium and hard), rule 2c is read again with `identify_deep` in place of identify, against the same two-push nominal-belief loss. The explanation holds on a row if the verdict turns to "holds". The result is the count of rows that turn, out of ten.
- Reported beside them: `identify_deep` against identify per tier and level (success, mean pushes, gave-up count), and the cost in simulations.

Run 2, namo_worker: SPAR's search mode in the closed loop (Q4; searches with a believed simulator, group 2). Arms `spar_search_nominal_s{1,2,3}` and `spar_search_updated_s{1,2,3}`, all 600 problems, all 62 worlds and the frozen scene. Each step runs SPAR's registered best-first search (`hy5u-no-family-local-edge-keyhole600-1mm-v1`, hmax 2, mean5, raw q, discount off, no-op dedupe and jam pruning on, 3000 calls per step) from the true state in the believed simulator. The arm executes the first push of the plan in the true world and searches again from what it sees. If a search finds no plan within 3000 calls the arm gives up. It stops at the open or at 10 executed pushes. An executed push that leaves the true state unchanged (every pose within 1e-6) is left out of the next search's first layer until the state changes, as closed_loop.py's tabu list does; it still costs a push. The nominal arm always believes the family's control level. The updated arm keeps the family's levels consistent with every executed push, as identify does (1 mm, 0.5 degrees; if none match, the closest). It searches in the best-fit consistent level: the smallest sum, over executed pushes, of the larger of the pushed block's and the car's x-y position errors in mm, ties to the control level, so its first push equals the nominal arm's. The frozen scene runs with the mass family: the nominal arm believes 0.1 kg, the frozen physics, and the updated arm's candidates are the mass levels. Whole-scene worlds use the matching door sweep's levels as candidates, so the true world is never a candidate (a wrong model class). Pass rule: rule 2c with the updated arm against the nominal arm, the loss being the nominal arm's change from the frozen scene to the world, tested where it reaches 2a, on oracle-solvable problems and on all problems; immovable door objects, at most half the nominal arm's pushes. If the smoke-test cost rules out three seeds, seed 1 alone runs, decided from cost before any full result.

Run 3, namo_worker: the retry rule as a closed-loop policy (Q5, and Q4 read across groups with a label; a policy, group 1). Arms `retry_contact_s{1,2,3}` and `retry_side_s{1,2,3}` on SPAR's ppn loop (same seeds, no-op guard and jam pruning, 10 executed pushes), all 600 problems, all 62 worlds and the frozen scene. Push 1 is SPAR's top push. After a push that leaves the goal closed, `retry_contact` takes SPAR's top-ranked push on the same object and edge (any depth), and `retry_side` the top-ranked push on the same object and side (`face()` in `second_push.py`: 15 edge points per side). The contact or side retried is that of the last push that cost a push, whether or not it moved anything; a push skipped by jam pruning costs nothing and changes nothing. If no such push is left at the current state (none in its pool, or the guard and pruning removed them), the arm takes SPAR's top push overall, and that push's contact or side is the one retried next. Pass rule: rule 2c against SPAR's plain policy. A retry arm passes on a tier and level if it wins back at least half of SPAR's loss from the frozen scene to the world, in success or mean pushes, tested where that loss reaches 2a, on oracle-solvable problems and on all problems. Each retry arm's change from SPAR in the frozen scene is reported as its cost.

## Run

Commits on `hidden-physics`, local, not pushed (no push without Dhruv's go-ahead): `b27e7b1c` and `063a5043` (stall test), `63497398` and `959d2264` (set v2), `17be1d99` (push_contacts), `993438b7` (second_push), `f4bc3f48` (identify_plan).

Set v2 controls, flip check on 6 one-push problems (indices 3, 4, 103, 104, 203, 204; 515 first pushes) on arrakis: dm010, df10 and dc10 match the frozen run exactly on every push (block pose, car pose and reachable count). dm500 opens nothing.

Wall and block controls, the same 6 problems: dw10 and db10 match frozen exactly on every push. dw02 moves blocks on 5 of 6 problems and flips 0 to 15 openers; db15 changes poses on 2.

Contact count: SLURM 2048918 on rlab1, problems 40 and 277 on arrakis, results `$NAMO_SCRATCH/hidden_physics/push_contacts_v1/` (`_v1` is the run name; it ran today on the frozen scene). Previews on the v1 door-mass sweep, background only: second-push slice SLURM 2048926 and two-push identify SLURM 2048963, both on rlab1. Wall and block friction families: `959d2264`.

Closed-loop pair (Q4), `closed_loop.py` at `ea338bdd` (sha256 `893a5629` on every node), Amarel partition `main`, 32 CPUs per task, `/scratch/dm1487/namo_main_hp/cl.sbatch`. Door sweeps: cl_mass 65227808 (40 tasks), cl_car 65227809 (30), cl_floor 65227810 (20), cl_wall 65227811 (20), cl_block 65227812 (20). Whole-scene, with the door sweep's levels as candidates and the 10 whole-scene worlds as truths: cl_wmass 65234642 (80), cl_wcar 65234643 (50), cl_wwall 65234644 (50), cl_wblock 65234645 (50). Mass task 32 was preempted after 1 h 15 min, leaving 8 problems; 65243838 reran them (1 h 01 min; finished problems are skipped). Whole-scene mass task 75 had five slow problems queued; 65248585 ran the last three (523, 126, 127) on their own. Task 75 then spent 3.3 h on problem 510, so 65248859 ran 128 and 510 on fresh nodes; task 75 finished 510 first, and the rest of task 75 and the duplicate 510 run were cancelled. Problems 126, 127 and 523 come from 65248585 and 128 from 65248859; no file was written twice. Five problems (40, 277, 373, 463, 504) refuse the certified start on Amarel and write no file; they ran on westeros, 12 workers, for all nine families, and were copied in with no clashes. Every family has all 600 problems in `$NAMO_SCRATCH/hidden_physics/closed_loop_v2/<family>/`. Reports: `q4_report.py` (`7bd6e647`, table mode `48c21c59`, within-k at k = 1, 2, 3, 5, 10 in the commit that adds this section) to `q4_v2/<family>.txt` and `q4_v2/<family>_table.md`.

Core-hours (sacct, elapsed × allocated CPUs; allocated, not busy). Closed loop on Amarel, 14,714 in all: whole-scene mass 5,802 + 33 for the reruns, whole-scene car 3,647, mass 2,405 + 32 for the preempted task's rerun, block-block 758, floor 447, wall 431, whole-scene wall 419, whole-scene block-block 417, car 322, smoke test 0.6. Whole-scene car took nine times the whole-scene wall and block-block runs for the same 50 tasks; not looked into. Westeros, the five problems in nine families: about 34 core-hours at most (12 workers, about 168 minutes in all). namo_worker's runs (flip check, two-push map, SPAR and Random) are its own to report; by sacct earlier today they come to about 6,600.

Run 1 (namo_main), notes to the end of the run, 2026-12-18 19:46, with the merge check and core-hours at the end. CS only, on the direct boxes westeros (72 cores) and arrakis (32 cores), no SLURM. Pair lists are `closed_loop_deep/pairs/<family>.json`, outputs `closed_loop_deep/full/<family>/` with the host in each file, and the replayed recordings `closed_loop_v2/<family>`. Start, 2026-12-15 18:51 at `fb3e6c05` (closed_loop.py sha256 `2d4d6f25`), one process per family (`full.sh`): mass in 4 shards and one process each for floor, wall, car, block, whole-scene car, wall and block on westeros, whole-scene mass in 2 shards on arrakis. Rebalancing, 2026-12-16 10:53: `8708f1d1` added `--claim` (sha256 `03f47498`, decisions unchanged), so several processes can share one family's list. I stopped the 4 mass shards, the floor process and the 2 whole-scene mass shards. That killed their 7 in-flight units, which had written nothing, since a unit saves only at its end; each reran from scratch under a claim. Claim lanes (`lane.sh`) took over: w1-w5 (7 workers each, westeros) on floor and then mass, a1-a2 (10 workers each, arrakis) on whole-scene mass. As each remaining single-family process finished, `add_lanes.sh` started a 4-worker lane on mass in its place (wall 17:24, whole-scene wall 19:04 and car 21:29 on 12-16, block 00:39 on 12-17). Whole-scene car and block, 12-16 18:56: lanes h1 and h2 (4 workers each) on the whole-scene block list, with the old process's in-flight problem 510 claimed for it. `handover.sh` stopped the old whole-scene car process at 19:08, after it saved its in-flight problem, and started a 4-worker lane in its place. My slip: at 03:02 on 12-17 the same script stopped the old whole-scene block process after it saved 510 (96,053 s, the longest unit so far), but its stop pattern also matched lanes h1 and h2 and killed their in-flight units 567 and 588. Their claims stayed, so nothing reran them until I found it at 09:19. I cleared the two claims, and lanes rb1 and rb2 (5 workers each, westeros) rerun both from scratch from 09:20. 12-17 02:56: lanes c1 and c2 (6 workers each, westeros) on whole-scene car, and `relane.sh` starts a 6-worker lane whenever a westeros lane finishes while any whole-scene car, whole-scene mass, mass or whole-scene block problem is unclaimed. Done by 09:18 on 12-17: floor, wall, car, block, whole-scene car and whole-scene wall. Left: mass 156 of 597 problems, whole-scene mass 158 of 492, whole-scene block 2 of 22. Every lane was using CPU at about 09:25 and no process was stuck in disk sleep, the fault that hung two run 2 units on rlab1. End, 2026-12-18. The last two problems, mass 588 and whole-scene mass 567, saved at 19:46; every problem in the nine pair lists has its file, 1,607 in all. Merge check (`deep_merge.py check`, `closed_loop_deep/report/<family>_check.txt`): 5,373 deep runs. 5,368 began with the recorded pushes and 5 did not (whole-scene wall 2, whole-scene mass 3). The replay lost a recorded push in 3 (whole-scene wall 1, whole-scene mass 2). In 7 a replayed push opened on this machine but not in the recording, or the reverse (floor 1, car 1, whole-scene car 2, whole-scene wall 1, whole-scene mass 2). In 104 (1.9%) the two-push rule found a plan at the recorded give-up state on this machine, so no deep search ran there. All of these stay in the counts. Core-hours: each output file records its wall seconds and its pool width. Seconds times width over all 1,607 problems gives 4,944 worker-hours, an upper bound (workers allocated, not CPU busy): westeros 3,645 (1,134 problems), arrakis 1,120 (376 problems), and 178 for the 97 replay-smoke problems of 12-15, saved before the files recorded the host. Wall time 2026-12-15 18:51 to 2026-12-18 19:46, about 73 hours. Run 3 for comparison: rlab1 SLURM 2056000 used 173 busy core-hours (sacct TotalCPU), plus 0.7 for its smoke 2055943, 6.2 on Amarel for problems 303 and 599, and at most about 12 on westeros (problems 40, 277, 373, 463, 504; 8 workers for 1 h 26 min). The three runs together come to about 7,550, under the 15,000 estimated before the start.

Run 2 (namo_worker), notes to 2026-12-17 13:15; the run is complete, with core-hours and the completeness check at the end. CS only, rlab1 SLURM partition `unlimited`, except problems 303 and 599. SLURM 2055999 (`b3106894`, 56 long-lived fork workers, 300G) started 2026-12-15 11:58 and was killed out of memory at 19:35 after 1,945 units, because each worker kept the peak memory of its largest unit. 2056950 (`9b70b71f`, forkserver with one task per worker) broke at 19:42 on its first worker replacement (Python 3.11 SemLock error). 2056953 (`8977a533`, 600G, 48 h, ends 2026-12-17 19:56) started 2026-12-15 19:56. It lists the pending units, sorts them longest first, and runs each unit as its own process (`followup_v2/spar.sbatch` and `spar_one.sh`, xargs -P 56). A unit writes all its rows only when it ends, so a killed unit leaves none. Side runner, 2026-12-16 20:11: the 13 heaviest unstarted mass units (`followup_v2/side_2056953.txt`) run as job step 2056953.1 so they finish inside the limit. The main xargs went from 56 to 43 slots first, and `spar_one.sh` skips those 13 in the main list (13 "skipped" events). The side log `spar_side-2056953.out` stops after its start line: the srun client that carried its output died with the ssh session while the step kept running, so these units are checked by their row files. Hung units, 2026-12-17: 118 wall s1 and 568 mass s2 stuck in an NFS call from about 02:30-02:40 (state D, wchan `rpc_wait_bit_killable`; 3 s of CPU in 6.75 h and 20 min in 7.1 h, where their other seeds take minutes and 1.3-1.5 h). namo_worker found them at 09:18, when NFS answered fresh reads and writes in 3-20 ms, and killed both workers at about 09:22 (kill -9 after checking owner, state and unit). That put two `BrokenProcessPool` "failed" events for them in `spar_rlab1-2056953.out`. Job step 2056953.2 (`followup_v2/rerun_hung.sh`, log `spar_rerun-2056953.out`) reran both from 09:23; 118 wall s1 took 12 s. SIGSTOP at about 09:30 on the main xargs (pid 355594): once its last two units ended, the batch script would have exited and SLURM would have killed steps .1 and .2, including side unit 166 mass s1 at 13 h. The stopped xargs keeps the batch script waiting while its running units finish; it gets SIGCONT once no unit process is left. Follow-on SLURM 2066048 (afterany:2056953) is the fallback for anything still pending. Problems 303 and 599: Amarel 65358581 (30 units, 30 CPUs, 2026-12-17 04:13 to 09:15, 151 core-hours), rows in `spar_search_v2/results_amarel`. Their CS rows all give up at step 0 with no push (the known CS trap on these two problems) and stay on disk as a check. End, 2026-12-17. Side unit 166 mass s1 saved at 13:09 after 16.97 h. With no unit left, namo_worker cancelled the follow-on 2066048 at 13:14 (nothing pending, as namo_main asked) and sent SIGCONT to the main xargs; 2056953 ended at 13:14:56. sacct marks it FAILED with exit code 123 from xargs. namo_worker had replaced `spar_one.sh` at 20:10 on 12-16 to add the side-runner skip, and the 55 copies running at that moment lost their NFS file handle. Each failed while reading the rest of the script ("Stale file handle"), after its unit had saved, so no row was lost. Completeness, by row files: 226,800 of 226,800 CS rows (600 problems x 63 worlds x 6 arms) in `spar_search_v2/results_rlab1` and `results_westeros`, none in both, every file one row that parses, plus all 756 Amarel rows for 303 and 599. Problems 40, 277, 373, 463 and 504, which refuse the certified start on rlab1 and Amarel, ran on westeros as in run 3 (75 units, 8 workers, 2026-12-15 11:59 to 14:38, `b3106894`, log `spar_westeros.out`). The 2056953 log accounts for all 6,979 units it listed: 6,964 saved, 13 skipped for the side runner, and 2 failed by the kill and saved by step .2. It also holds two MuJoCo "Nan, Inf or huge value in QACC" warnings, not traced to a unit. The same-box check (`followup_v2/context_check.py`) finds all 2,520 smoke episodes identical step for step to the full run. Core-hours: sacct shows 2 allocated CPUs per rlab1 job, because the jobs set no CPU count and the partition does not hold them to it, so elapsed x allocated (98) undercounts. Busy CPU from sacct TotalCPU: 2055999 410, of which about 66 is work lost at the OOM (410 minus the 345 hours its 1,945 saved units ran); 2056950 0.2; 2056953 1,835 (main 1,742, side 92, rerun 1.1). That is 2,245 on rlab1, plus at most 21 on westeros (8 workers, 2 h 39 min) and 151 on Amarel (elapsed x allocated), about 2,417 in all.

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

Answer for the first push, prior named: if the planner knows the distribution of the door's physics and only the draw is hidden, knowing the draw in advance adds 0-5 points (largest on hard for floor, car and wall friction). If it must estimate that distribution from 9 sampled scenes, 3-5 points for mass (wm). If the true physics is a level it never planned for, 0.5-16 points pooled (largest for mass and floor friction, under 2 for block-block) and up to 55 at one level (easy, 1.0 kg). Best blind minus nominal, the value of hedging at all, is in the per-level table: +11 to +17 on easy and medium mass at 0.2-0.3 kg, within ±5 on hard. At the control level hedging over the other levels costs 8 points on hard (92 vs 100). The multi-push answer comes from the closed loop (Q2, Q4).

Two-push problems. Same three rows from namo_worker's v2 two-push map (`scripts/hidden_physics/map2_compact.py`, then `q3_levels.py --map2`; output `q3_v2/two_push.txt`). Here the blind choice is the first push only, and a first push counts if it opens or some finish after it opens in the true world, so the finish is picked knowing the outcome. Oracle = the problem is solvable within two pushes. Ties break by push name, not pool order; on wm/wc/ww/wb this reproduces namo_worker's leave-one-out within 0.3 points. Oracle minus best blind first push, points, easy / medium / hard:

| Blind first push hedges over | Mass | Floor | Car | Wall | Block-block |
|---|---|---|---|---|---|
| A. Every level, true weights | +2.9 / +5.0 / +6.4 | +3.2 / +5.5 / +13.5 | +0.2 / +1.5 / +8.0 | +1.2 / +5.0 / +11.0 | +0.0 / +0.2 / +1.5 |
| B. 9 other whole-scene draws (namo_worker) | +5.9 / +8.8 / +7.7 | no whole-scene floor family | +0.6 / +2.3 / +10.7 | +1.8 / +6.8 / +11.1 | +0.1 / +0.5 / +1.8 |
| C. Other levels, true level left out | +22.0 / +22.1 / +13.9 | +25.5 / +25.8 / +27.0 | +5.8 / +11.8 / +18.2 | +9.0 / +19.0 / +22.0 | +1.5 / +2.8 / +3.5 |

Weights as in the one-push table (mass on the whole-scene draw; with all six mass levels equal, A reads +2.5 / +3.8 / +4.8 and C +17.7 / +16.2 / +10.3). On two-push problems with one door object (81 / 73 / 74), wm gives +4.3 / +9.3 / +7.0 and the door-only twins +4.3 / +8.5 / +6.6, so again the other blocks' masses add under 1 point.

Two-push problems gain more from knowing the physics than one-push problems. On hard, row A rises from 1.7 to 6.4 points for mass, 5.0 to 13.5 for floor friction and 4.2 to 11.0 for wall friction. A setup push has to leave the blocks where a finish works, and that position moves with the physics more than "does it open" does. Answer for two-push problems, prior named: 0-14 points if the planner knows the distribution, 0-11 from 9 sampled scenes, 2-27 pooled for a level it never planned for.

### Q4. Does identifying the physics from pushes cut the number of pushes?

Yes on the problems a plan of two pushes can solve, at every door level and in the whole-scene friction worlds. It falls short in two places: problems that need three or more pushes, because the planner looks only two pushes ahead, and whole-scene mass, where no candidate matches the true world. On the problems the two-push oracle solves, identify-then-plan wins back at least half of the nominal-belief planner's loss on every tier and level where that loss reaches the rule 2a thresholds: 0.2 to 0.5 kg, every friction level, the immovable door, and the whole-scene friction worlds. On all problems, leaving out the creep-only 1.0 kg level, it fails rule 2c on seven rows, all two-push: 0.3 kg hard, 0.5 kg easy, medium and hard, car friction 1.5 hard, floor friction 2.0 hard, and whole-scene car friction hard. Whole-scene mass adds one failure on oracle-solvable problems (two-push hard, door movable) and three on all problems (one-push hard, two-push medium and hard). Every failure on all problems comes from the problems the two-push oracle cannot solve in that world, which need three or more pushes there; the whole-scene mass failure on oracle-solvable problems has its own cause, below. Identify looks only two pushes ahead and gives up when it finds no plan that short, so on those problems it solves no more than the nominal-belief planner, and at 0.3 and 0.5 kg fewer. Mean pushes counts an unsolved run at 10 whether it stopped after one push or ten, so stopping early earns nothing.

The split on the failing two-push hard rows, problems solved out of n, control level / nominal-belief planner in the world / identify in the world:

| Row | Oracle-solvable in that world | Not oracle-solvable in that world |
|---|---|---|
| Car friction 1.5 | 65 / 59 / 64 of 65 | 34 / 17 / 17 of 35 |
| Floor friction 2.0 | 41 / 31 / 39 of 41 | 58 / 44 / 41 of 59 |
| 0.3 kg | 26 / 17 / 26 of 27 | 73 / 40 / 32 of 73 |
| 0.5 kg | 7 / 4 / 7 of 7 | 92 / 25 / 11 of 93 |
| Whole-scene car, pooled | 826 / 768 / 812 of 832 | 164 / 73 / 85 of 168 |
| Whole-scene mass, door movable, pooled | 350 / 317 / 324 of 352 | 503 / 248 / 214 of 506 |

Setting. All 600 frozen problems: 300 one-push and 300 two-push, 100 per tier each. Tier is the share of pushes that open (one-push) or set up a finish (two-push) in the frozen scene: hard under 5%, medium 5 to 30%, easy 30% or more. Worlds: set v2's five door sweeps, where the door objects take one level of mass or of one friction and every other block stays frozen, and the four whole-scene families, where every block draws its own value (10 worlds each). Hidden from the planner: the level, or every block's draw. Budget: 10 executed pushes. Every push executed in the true world counts, failed ones included.

Method. Both arms are searches with a believed simulator. The same code runs both (`closed_loop.py`, `ea338bdd`); they differ only in the belief. The nominal-belief planner believes the control level (0.1 kg, or friction 1.0) and never updates, so at the control level it is the planner in the frozen scene. Identify-then-plan starts by believing every level of the family. After each push it keeps the levels whose prediction of that push matches what the pushed block and the car did, within 1 mm and 0.5 degrees. Each step executes the push that opens in the most believed levels within two pushes. A run ends when the goal opens, when no push opens any believed level within two pushes (the planner gives up), when the pool is empty, or at 10 pushes. Each level in turn is the true world.

Rule 2c compares the two. The nominal-belief planner's loss is its change from the control level to the world, in success or in mean pushes; identify passes if it wins back at least half of that loss. The rule applies where the loss reaches rule 2a's thresholds (a success drop of 10 points with sign test p < 0.01, or a mean rise of 1 push). Smaller losses are marked "under 2a". Every row is read twice: on the problems the two-push oracle (exhaustive search in the true world) solves in that world, which is rule 2's set, and on all problems.

The whole-scene runs are identification under a wrong model class. The candidates still vary only the door objects, all together, so the true world is never among them and identify can only settle on the nearest level. They are pooled per family, 1,000 runs per row, and whole-scene mass is split by whether some door object drew 5 kg.

These numbers are not compared with SPAR (Q2, a policy with no simulator at decision time) or with the oracle.

Rule 2c verdicts, holds / fails, on rows where the nominal-belief planner's loss reaches the 2a thresholds. Each door sweep has 6 rows per non-control level (one-push and two-push, three tiers each); each whole-scene family has 6 rows.

| Family | Oracle-solvable problems | All problems | Fails on all problems at |
|---|---|---|---|
| Mass 0.2 / 0.3 / 0.5 kg | 17 / 0 | 13 / 4 | 0.3 kg two-push hard; 0.5 kg two-push easy, medium, hard |
| Mass 1.0 kg, creep-only (decides nothing, rule 3) | 5 / 1 | 1 / 5 | every row but one-push easy; the oracle-solvable fail is one problem |
| Mass 5.0 kg, immovable (rule 4) | 6 / 0 | same rows | identify stops after 1.00 to 1.03 pushes, the nominal-belief planner spends 3.49 to 10.00 |
| Floor friction 0.5 / 1.5 / 2.0 | 13 / 0 | 12 / 1 | 2.0 two-push hard |
| Car-block friction 0.2 / 0.5 / 1.5 | 8 / 0 | 7 / 1 | 1.5 two-push hard |
| Block-wall friction 0.2 / 0.5 / 1.5 | 5 / 0 | 8 / 0 | |
| Block-block friction 0.2 / 0.5 / 1.5 | 0 / 0 | 0 / 0 | every row under 2a |
| Whole-scene car friction | 1 / 0 | 1 / 1 | two-push hard |
| Whole-scene wall friction | 1 / 0 | 2 / 0 | |
| Whole-scene block-block friction | 0 / 0 | 0 / 0 | every row under 2a |
| Whole-scene mass, door movable | 5 / 1 | 3 / 3 | one-push hard; two-push medium and hard. The oracle-solvable fail is two-push hard |
| Whole-scene mass, some door object immovable (rule 4) | 6 / 0 | same rows | identify spends 1.02 to 1.99 pushes, the nominal-belief planner 4.02 to 8.92 |

Success within 10 pushes (%) / mean pushes (unsolved counted at 10), identify-then-plan vs the nominal-belief planner, all problems. Control levels are dm010, df10, dc10, dw10, db10. At 5 kg the cell is pushes spent before stopping.

| Level | One-push easy | One-push medium | One-push hard | Two-push easy | Two-push medium | Two-push hard |
|---|---|---|---|---|---|---|
| 0.1 kg (control) | 100/1.01 vs 100/1.00 | 100/1.00 vs 100/1.00 | 99/1.28 vs 100/1.00 | 100/2.01 vs 100/2.00 | 99/2.10 vs 100/2.00 | 93/2.61 vs 99/2.08 |
| 0.2 kg | 100/1.00 vs 98/1.74 | 99/1.30 vs 91/2.90 | 97/2.03 vs 91/3.37 | 98/2.16 vs 87/4.60 | 95/2.63 vs 88/5.17 | 86/3.72 vs 75/5.98 |
| 0.3 kg | 100/1.02 vs 98/2.29 | 99/1.40 vs 86/4.08 | 96/2.26 vs 88/4.55 | 96/2.46 vs 78/6.21 | 76/4.32 vs 71/6.92 | 58/5.75 vs 57/7.59 |
| 0.5 kg | 100/1.13 vs 88/3.75 | 99/1.86 vs 72/6.14 | 90/3.11 vs 64/7.18 | 59/5.63 vs 43/8.58 | 39/7.21 vs 37/8.91 | 18/8.68 vs 29/9.25 |
| 1.0 kg, creep-only | 89/2.35 vs 54/7.42 | 42/6.60 vs 19/9.22 | 16/8.75 vs 12/9.48 | 7/9.48 vs 1/9.98 | 1/9.92 vs 0/10.00 | 2/9.86 vs 1/9.93 |
| 5.0 kg, immovable | 1.02 vs 9.85 | 1.00 vs 9.94 | 1.01 vs 10.00 | 1.01 vs 9.54 | 1.03 vs 8.32 | 1.02 vs 3.49 |
| Floor 0.5 | 100/1.01 vs 99/1.23 | 99/1.10 vs 98/1.43 | 99/1.27 vs 96/1.90 | 95/2.20 vs 89/3.42 | 90/2.75 vs 81/4.30 | 83/3.49 vs 64/5.66 |
| Floor 1.0 (control) | 100/1.01 vs 100/1.00 | 100/1.02 vs 100/1.00 | 100/1.21 vs 100/1.00 | 100/2.02 vs 100/2.00 | 100/2.05 vs 100/2.00 | 96/2.48 vs 99/2.08 |
| Floor 1.5 | 100/1.01 vs 98/1.61 | 100/1.20 vs 93/2.44 | 100/1.70 vs 91/2.86 | 100/1.99 vs 93/3.74 | 97/2.39 vs 90/4.18 | 93/3.01 vs 81/4.89 |
| Floor 2.0 | 100/1.02 vs 99/1.67 | 100/1.31 vs 94/2.80 | 98/2.00 vs 94/3.12 | 100/2.08 vs 88/4.57 | 94/2.76 vs 85/5.15 | 80/4.16 vs 75/5.77 |
| Car 0.2 | 100/1.01 vs 99/1.29 | 99/1.11 vs 95/1.63 | 98/1.53 vs 92/2.69 | 97/2.07 vs 93/3.34 | 92/2.66 vs 79/4.66 | 87/3.26 vs 74/4.97 |
| Car 0.5 | 100/1.01 vs 99/1.15 | 100/1.02 vs 98/1.43 | 98/1.48 vs 96/1.62 | 99/1.94 vs 94/2.85 | 100/1.97 vs 95/3.18 | 95/2.55 vs 84/3.71 |
| Car 1.0 (control) | 100/1.01 vs 100/1.00 | 100/1.02 vs 100/1.00 | 100/1.28 vs 100/1.00 | 100/2.00 vs 100/2.00 | 100/2.04 vs 100/2.00 | 99/2.16 vs 99/2.08 |
| Car 1.5 | 100/1.01 vs 99/1.22 | 99/1.10 vs 99/1.32 | 99/1.35 vs 97/1.76 | 99/2.03 vs 97/2.75 | 99/2.14 vs 94/3.39 | 81/3.78 vs 76/4.81 |
| Wall 0.2 | 100/1.00 vs 100/1.01 | 100/1.01 vs 98/1.30 | 99/1.21 vs 95/2.01 | 97/2.00 vs 89/3.20 | 97/2.06 vs 83/4.00 | 79/3.73 vs 51/6.27 |
| Wall 0.5 | 100/1.00 vs 100/1.01 | 100/1.00 vs 99/1.16 | 100/1.16 vs 98/1.49 | 99/2.01 vs 96/2.72 | 99/2.02 vs 95/3.09 | 91/2.90 vs 71/4.77 |
| Wall 1.0 (control) | 100/1.00 vs 100/1.00 | 100/1.00 vs 100/1.00 | 100/1.14 vs 100/1.00 | 100/2.06 vs 100/2.00 | 100/2.03 vs 100/2.00 | 99/2.27 vs 99/2.08 |
| Wall 1.5 | 100/1.00 vs 100/1.03 | 100/1.01 vs 99/1.22 | 100/1.31 vs 98/1.67 | 100/2.07 vs 97/2.76 | 99/2.28 vs 96/3.28 | 95/2.71 vs 93/3.35 |
| Block-block 0.2 | 100/1.00 vs 100/1.03 | 100/1.00 vs 100/1.05 | 99/1.18 vs 98/1.30 | 100/2.00 vs 99/2.20 | 96/2.32 vs 96/2.40 | 97/2.33 vs 93/2.68 |
| Block-block 0.5 | 100/1.00 vs 99/1.09 | 100/1.00 vs 100/1.04 | 99/1.15 vs 99/1.16 | 100/2.00 vs 100/2.05 | 100/2.01 vs 99/2.17 | 97/2.27 vs 97/2.35 |
| Block-block 1.0 (control) | 100/1.00 vs 100/1.00 | 100/1.00 vs 100/1.00 | 100/1.03 vs 100/1.00 | 100/2.00 vs 100/2.00 | 100/2.01 vs 100/2.00 | 98/2.17 vs 99/2.08 |
| Block-block 1.5 | 100/1.00 vs 100/1.00 | 100/1.00 vs 100/1.02 | 100/1.04 vs 99/1.11 | 100/2.00 vs 100/2.06 | 100/2.03 vs 100/2.10 | 99/2.12 vs 97/2.31 |
| Whole-scene car, pooled | 100/1.01 vs 99/1.11 | 100/1.06 vs 98/1.35 | 99/1.40 vs 96/1.73 | 98/2.05 vs 96/2.77 | 97/2.25 vs 92/3.25 | 90/3.00 vs 84/3.79 |
| Whole-scene wall, pooled | 100/1.00 vs 100/1.01 | 100/1.01 vs 99/1.17 | 100/1.22 vs 98/1.56 | 99/2.09 vs 96/2.66 | 98/2.17 vs 94/3.11 | 91/2.96 vs 78/4.19 |
| Whole-scene block-block, pooled | 100/1.00 vs 100/1.03 | 100/1.00 vs 100/1.03 | 100/1.09 vs 99/1.13 | 100/2.00 vs 100/2.09 | 98/2.15 vs 99/2.19 | 97/2.33 vs 96/2.43 |
| Whole-scene mass, door movable, pooled | 99/1.17 vs 96/2.30 | 97/1.71 vs 87/3.63 | 90/2.78 vs 82/4.30 | 85/3.37 vs 74/5.38 | 76/4.32 vs 72/5.77 | 63/5.39 vs 66/6.16 |
| Whole-scene mass, a door object immovable, pooled | 1.02 vs 7.37 | 1.20 vs 7.41 | 1.31 vs 8.44 | 1.99 vs 8.92 | 1.88 vs 8.22 | 1.72 vs 4.02 |

The full per-row tables, with median pushes, the solved-within-k curve, the gave-up counts and both rule 2c readings with their numbers, are in [the Q4 tables](EXP-2026-12-14-unknown-physics-pushes-q4-tables.md) (`scripts/hidden_physics/q4_report.py --table`, outputs `q4_v2/<family>_table.md`).

Solved within k pushes. Identify's curve stops rising by k = 3: in every family but whole-scene mass at least 99.3% of its runs end within three pushes, opened or given up (whole-scene mass 95.2%). The nominal-belief planner's curve keeps rising to k = 10. Solved within 1, 2, 3, 5, 10 pushes, %, identify vs nominal:

| Row | Identify | Nominal-belief |
|---|---|---|
| 0.5 kg, one-push hard | 6 53 90 90 90 | 3 7 15 32 64 |
| 0.5 kg, two-push hard | 0 6 18 18 18 | 0 0 2 5 29 |
| Wall 0.2, two-push hard | 7 69 77 79 79 | 4 38 44 46 51 |
| Floor 2.0, two-push hard | 0 26 78 80 80 | 0 6 20 63 75 |
| Car 0.2, two-push hard | 0 65 87 87 87 | 0 35 51 65 74 |

At 0.5 kg on two-push hard problems the nominal-belief planner overtakes identify between 5 and 10 pushes.

How identify stops, over every non-control world, tier and horizon. "Gave up on a solvable problem" counts runs where identify gave up on a problem that the two-push oracle solves in that world or that the nominal-belief planner solved.

| Family | Identify: opened / gave up / 10 pushes / pool empty | Identify gave up, oracle-solvable / nominal solved / either | Nominal-belief: opened / gave up / 10 pushes / pool empty |
|---|---|---|---|
| Mass 0.2 kg | 575 / 25 / 0 / 0 | 4 / 5 / 9 | see the full tables |
| Mass 0.3 kg | 525 / 75 / 0 / 0 | 3 / 33 / 35 | |
| Mass 0.5 kg | 405 / 195 / 0 / 0 | 1 / 47 / 48 | |
| Mass 1.0 kg | 157 / 442 / 0 / 1 | 0 / 6 / 6 | |
| Mass, all five non-control levels, 5 kg included | 1665 / 1334 / 0 / 1 | 8 / 92 / 99 | 1431 / 383 / 1184 / 2 |
| Floor | 1728 / 72 / 0 / 0 | 9 / 17 / 25 | 1608 / 179 / 12 / 1 |
| Car-block | 1742 / 58 / 0 / 0 | 7 / 4 / 11 | 1660 / 125 / 15 / 0 |
| Block-wall | 1755 / 45 / 0 / 0 | 12 / 1 / 13 | 1658 / 131 / 11 / 0 |
| Block-block | 1787 / 13 / 0 / 0 | 1 / 1 / 2 | 1776 / 24 / 0 / 0 |
| Whole-scene car | 5838 / 159 / 3 / 0 | 23 / 11 / 32 | 5661 / 300 / 39 / 0 |
| Whole-scene wall | 5871 / 129 / 0 / 0 | 41 / 9 / 45 | 5645 / 331 / 24 / 0 |
| Whole-scene block-block | 5949 / 50 / 1 / 0 | 19 / 13 / 21 | 5932 / 68 / 0 / 0 |
| Whole-scene mass, movable and immovable together | 4534 / 1381 / 85 / 0 | 132 / 247 / 311 | 4231 / 569 / 1195 / 5 |

Why identify gives up on problems the nominal-belief planner solves at 0.3 and 0.5 kg. In all 80 such runs identify's belief was the true level alone, it had made one push, and the nominal-belief planner needed more than two pushes. Identification worked; in the true level no plan of two pushes or fewer opens the goal, and the planner reads that as unsolvable. The nominal-belief planner, believing 0.1 kg, keeps finding pushes it thinks will open, and the short pushes of a heavy block add up. These runs are why identify solves fewer than the nominal-belief planner on two-push hard problems at 0.5 kg (18 against 29). UNVERIFIED HYPOTHESIS: a deeper lookahead, or pushing on when no two-push plan exists, would recover these runs; not run.

Whole-scene mass is where the wrong model class shows. In 972 of the 5,116 identify runs with a movable door (19%), some push matched no candidate level and identify kept the closest one; at 0.2 to 0.5 kg in the door sweep that happened in 6 of 1,800. The candidates move every door object together and leave the other blocks at 0.1 kg, while in these worlds each block draws its own mass. On two-push hard problems the oracle solves, identify gave up on 26; in 21 of them every observation matched one level after one push, and that level has no two-push plan in the simulator while the true world does. That is the one oracle-solvable rule 2c failure in the study: the nominal-belief planner loses 9.4 points and 1.40 pushes, identify wins back 2.0 points and 0.59 pushes, short of the 0.70 needed.

What identifying costs when the physics is nominal. At the control level the nominal-belief planner has the right model, so identify's extra pushes there are the price of hedging its first push over levels that turned out wrong. On one-push hard problems it spends 0.03 to 0.28 more pushes for the same success (mass 1.28 vs 1.00; solved within one push 80 vs 100). On two-push hard problems it solves 93 vs 99 (mass), 96 vs 99 (floor) and 98 to 99 vs 99 (car, wall, block-block), spending 0.08 to 0.53 more pushes; the lost runs are gave-ups on problems both the oracle and the nominal-belief planner solve (mass 7, floor 4).

Problem 543 (two-push hard) is why that tier's control baseline reads 99, not 100. At the control level no push in the nominal-belief planner's 75-push pool solves it within two, and namo_worker's two-push map also marks it unsolvable at car friction 1.0 and 1.5 (solvable at 0.2 and 0.5). The frozen certificate says it is solvable; UNVERIFIED HYPOTHESIS: a cross-box knife-edge contact.

Not a Q4 answer, informs Q3 for more than one push. At the control level the nominal-belief planner is the planner that knows the physics, so the paragraph above is also what knowing the physics in advance is worth there: 0.0 to 0.3 pushes on one-push problems, and 0.1 to 0.5 pushes plus up to 6 points on two-push hard. At other levels no arm knew the true level from the start, so the closed loop gives no multi-push Q3 number there.

Supporting runs, two pushes only. Two-push first cut, mass sweep, one-push problems (`scripts/hidden_physics/identify_plan.py`, `identify_dm_v2/summary.txt`, 300 of 300 problems, 40 and 277 on westeros). Every arm makes the same first push, the one that opens in the most of the six levels (ties: one that opens in the frozen scene). Identify then keeps the levels consistent with what that push did and takes the second push that opens in most of them. Best = the best second push in the true level, the ceiling for any second push after that first one. Solved within two pushes, %:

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

### Follow-up runs 1-3, results (approved 2026-12-15)

Definitions and pass rules are in the Plan under "Follow-up arms"; run notes, checks and core-hours are under Run. Verdict counts here leave out 1.0 kg (rule 3). Run 1's counts also leave out rows at a family's control level, which have no loss by construction.

#### Run 1. Does looking further ahead fix identify's failing rows? (Q4, searches with a believed simulator)

Question. Identify-then-plan failed rule 2c on ten rows on all problems. The card's reading was that it plans only two pushes ahead, so it gives up on doors that need more. Run 1 tests that reading.

Setting. The door sweeps and whole-scene worlds of the two-push closed loop, all 600 problems. Only pairs (problem, true world) where identify or the nominal-belief planner gave up are rerun: 5,373 deep runs on 1,607 problems. Every other pair keeps its two-push result.

Method. `identify_deep` and `nominal_deep` replay their arm's recorded two-push run up to its give-up, then search as deep as the remaining budget (at most 9 pushes, beam 10) before giving up. `deep_merge.py` puts the deep runs in place of the gave-up runs, `q4_report.py` reads rule 2c, and `closed_loop_deep/tally.py` and `compare.py` count; outputs in `closed_loop_deep/report/` (`<family>_1a_table.md`, `<family>_1b_table.md`, `compare_all.txt`).

Results, 1b, the pass rule for the horizon reading: 8 of the 10 rows turn to holds. Success on all problems (percent), the two-push identify, identify_deep, and the two-push nominal-belief planner:

| Row | identify | identify_deep | nominal-belief | Rule 2c, all problems |
|---|---|---|---|---|
| 0.3 kg two-push hard | 58 | 89 | 57 | holds |
| 0.5 kg two-push easy | 59 | 91 | 43 | holds |
| 0.5 kg two-push medium | 39 | 86 | 37 | holds |
| 0.5 kg two-push hard | 18 | 76 | 29 | holds |
| Floor friction 2.0 two-push hard | 80 | 95 | 75 | holds |
| Whole-scene car two-push hard (n = 1,000) | 90 | 93 | 84 | holds |
| Whole-scene mass, door movable, one-push hard (n = 860) | 90 | 92 | 82 | holds |
| Whole-scene mass, door movable, two-push medium (n = 853) | 76 | 92 | 72 | holds |
| Car friction 1.5 two-push hard | 81 | 86 | 76 | fails: wins back 10.0 of the 11.5 points needed, 1.33 of 1.37 pushes |
| Whole-scene mass, door movable, two-push hard (n = 858) | 63 | 82 | 66 | fails: 16.4 of 16.8 points, 1.79 of 2.06 pushes |

Results, 1a, both arms deep, the loss being `nominal_deep`'s. Oracle-solvable: 48 holds, 1 fails, 65 under 2a. All problems: 53 holds, 2 fails, 59 under 2a. The two-push closed loop read 50, 1, 63 and 46, 10, 58 on the same rows. Looking further ahead helps the nominal-belief planner too, so its loss shrinks: wall friction 0.5 two-push medium and whole-scene car two-push medium drop under the 2a line on oracle-solvable problems, where identify had held. The rows that fail are the same as in 1b: whole-scene mass two-push hard (both readings) and car friction 1.5 two-push hard (all problems). Immovable door: holds on all 12 rows; `identify_deep` spends 1.02 to 2.51 pushes, `nominal_deep` 7.23 to 10.00.

`identify_deep` against identify. Giving up drops on every row that had gave-ups, and success rises with it. Two-push hard: 0.3 kg 58 to 89 (gave up 42 to 11), 0.5 kg 18 to 76 (82 to 24), whole-scene wall 91 to 96 (93 to 40 gave up of 1,000), whole-scene car 90 to 93 (101 to 64). At 1.0 kg, outside the counts: one-push hard 16 to 83, two-push easy 7 to 73. The one cost is on immovable doors, where `identify_deep` spends a little more before it stops: whole-scene mass two-push hard 1.72 to 2.40 pushes, two-push medium 1.88 to 2.51, 5 kg 1.01-1.03 to 1.02-1.09. It stays under half of `nominal_deep` on every row. Against the two-push nominal planner (1b's pairing, which scores only the ten rows), whole-scene mass immovable two-push hard reads 2.40 against 4.02, over the half line; reported, not scored.

Cost in simulations. The deep reruns used 17.6 million simulations for `identify_deep` and 10.4 million for `nominal_deep`, against 53.2 million for the whole two-push closed loop (both arms, every world, all 600 problems). Mass and whole-scene mass take 86% of `identify_deep`'s (7.0 and 8.2 million). Compute: 4,944 worker-hours on westeros and arrakis.

Run-to-run variation, beside every delta above. On a rerun, 6 of 104 two-push pairs that had not given up ended or moved differently (Plan, change after the smoke). At the replayed give-up state the two-push rule found a plan in 104 of 5,373 deep runs (1.9%). The row changes above are 3 to 58 points.

Answer. The horizon reading holds on 8 of the 10 rows: where identify failed, it was mostly giving up because it looked only two pushes ahead. With a deeper lookahead identify holds rule 2c on every tested row except car friction 1.5 two-push hard and whole-scene mass two-push hard (door movable), short by 1.5 and 0.4 points.

#### Run 2. Does SPAR's search gain from updating its simulator? (Q4, searches with a believed simulator; namo_worker)

Question. Q4 asked of SPAR's own search mode: does the arm that updates its believed simulator from executed pushes cut the pushes the nominal arm needs?

Setting. All 600 problems, 62 worlds and the frozen scene, seeds 1-3, two arms: 226,800 runs, none missing.

Method. `spar_closed_loop.py`, SPAR's best-first search (hmax 2, 3000 calls) in the believed simulator at every step; the first push of the plan runs in the true world. Tables `spar_search_v2/report/run2_rule2c.md` with its README, from `report_rule2c.py` at `585fcdb0`.

Results. Frozen scene: the two arms match on all 12 rows, as designed. Immovable door: holds on all 12 rows; at 5 kg the updated arm spends 0.99 to 1.07 pushes against 3.47 to 10.00. Oracle-solvable: 14 holds, 12 fails, 118 under 2a. The holds are two-push medium and hard rows. Every one-push row that reaches 2a fails, because both arms share the first push. All problems: 4 holds, 31 fails, 109 under 2a; only wall friction holds. On heavy blocks the updated arm, believing the heavy block, finds no two-push plan within 3000 calls and gives up, while the nominal arm keeps pushing and the block creeps open: 0.5 kg two-push hard, 14.3% solved against 52.0%. This is the horizon effect run 1 measured for identify, in SPAR's search.

Answer. Partly. Updating wins where the door cannot move (about one push instead of most of the budget) and on two-push medium and hard rows a two-push plan can solve. With a two-push horizon it loses on all problems at heavy mass.

#### Run 3. Does a retry rule do as well? (Q5, and Q4 across groups with a label; a policy; namo_worker)

Question. Can SPAR's plain policy win back its loss from unknown physics with a simple rule: after a push that leaves the goal closed, retry the same contact, or the same side?

Setting. All 600 problems, 62 worlds and the frozen scene, seeds 1-3, arms `retry_contact` and `retry_side`: 226,800 runs, paired with SPAR's plain policy runs of the same seed (340,200 runs in the tables, none missing).

Method. SPAR's ppn loop with the retry choice after a failed push (Plan, run 3). Tables `retry_v2/report/run3_rule2c.md` from `report_rule2c.py`; problems 303 and 599 from Amarel.

Results. Rule 2c holds on no row for either arm. Oracle-solvable: 3 rows reach 2a (0.5 kg one-push medium and hard, wall friction 0.2 two-push medium) and both arms fail all 3. All problems: 12 rows reach 2a and both arms fail all 12. On every failing row outside 1.0 kg, both retry arms solve fewer problems than plain SPAR in the same world, by 2.3 to 29.7 points. In the frozen scene they cost two-push success: `retry_contact` 13.7, 14.7 and 18.0 points (easy, medium, hard), `retry_side` 8.0, 12.3 and 9.3. The closest miss is outside the counts: `retry_side` at 1.0 kg one-push easy, oracle-solvable, wins back 26% of the loss (2.6 points short of half).

Cross-machine. Plain SPAR's rows ran on Amarel (595 problems) and westeros (5); the retry arms ran on rlab1. A check on Amarel (job 65359493, 20 problems, every world and arm-seed) made the same decisions in 98.1% of episodes (7,419 of 7,560). 141 episodes changed outcome in pushes or success (68 better on Amarel, 73 worse; 115 in problem 574), and 54 flipped solved or unsolved. Net success, Amarel minus CS, is -0.13 points for `retry_contact` and -0.34 for `retry_side`, too small to move any verdict (`followup_v2/amarel_check_policy/README.md`).

Answer. No. Neither retry rule wins back half of SPAR's loss on any tested row, and both cost SPAR success in the frozen scene.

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
