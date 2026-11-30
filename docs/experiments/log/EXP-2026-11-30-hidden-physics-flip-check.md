---
type: experiment
status: complete
created: 2026-11-30
updated: 2026-11-30
metric: "Frozen one-keyhole 600, the 300 one-push problems: every candidate first push rerun in the frozen scene and in seven hidden-physics copies; per tier, the share of certified openers that stop opening, other pushes that start opening, problems left with no one-push opener, and how far the pushed block lands from the frozen run."
tags:
  - experiment
  - hidden-physics
  - one-keyhole
---
# Does the simulator feel hidden block physics? First-push flip check on the 600

Hidden-physics project (branch `hidden-physics`, separate from the SPAR paper). Dhruv, 2026-11-30: "Lets do both 600 and testsetv3. Prioritize 600 first" [USER]. The problem: the same region-opening episode, but each block's centre of mass and friction are hidden and differ from the simulator, and the robot has no simulator at deployment. The literature study (`reports/Reactive pushing with hidden physics.md`) asked for this check first: the car's flat face holds a pushed block's heading to the car's within 0.3 degrees, so a moved centre of mass might change no push outcome, and a benchmark built on it would measure simulator noise.

## Plan

Scenes. `scripts/hidden_physics/make_variants.py` writes seven copies of each of the 600 frozen scenes to `$NAMO_SCRATCH/hidden_physics/keyhole600_variants_v1/` (manifest with every block's offset and friction). Every movable block in the room changes. com20/com40/com60 move the centre of mass 20/40/60% of the way to the block's edge with an explicit `<inertial>`, along a direction fixed per block (sha256 of problem id and block), so the three levels move each block along one line; offsets are 9/18/27 mm median, 16/32/48 mm largest. Mass (0.1 kg) and the inertia of a uniform box stay. mu05/mu15 set block-floor friction to 0.5/1.5 with one explicit `<pair>` per block; today it is 1.0, the larger of block 1.0 and floor 0.5, and a pair is the only way below 0.5. com0 and mu10 are controls with the same elements at today's values. The frozen scenes, v1 XMLs and the car config are untouched; these are deliberate copies, not a fit of the nominal physics.

Start. A copy cannot reproduce the certified state by loading: the environment settles a scene on load, and com0 lands 1e-18 off. `run_one_keyhole_frozen.initialize` now loads and checks the frozen scene as always, then sets the copy to that start with `set_full_state` (zero velocities, which every simulated push in the search does anyway) and requires the positions to match bit for bit. Checked with mujoco 3.2.7 first: a zero-offset inertial reproduces the compiled inertia (5e-20), and a pair replaces the default contact instead of adding one.

Check. `scripts/hidden_physics/flip_check.py` takes each one-push problem's candidate first pushes (the pool Random searches, frozen door objects), requires it to equal the certificate's `root_evidence`, and runs every push once from the start in the frozen scene and in each copy. It records whether the push opens (20% of target points reachable), the reachable count, and where the pushed block and the car end up.

## Run

Commits `1000fc09` (copies, runner, check) and `21e1c0f2` (sharding); bindings built on arrakis at `NAMO_MARCH=x86-64-v2`. Three SLURM jobs on rlab1 (1505749, 1505779, 1505780), 92 workers. Problems 40 and 277 refuse the certified start on the CS EPYC nodes, as in every earlier 600 campaign, and ran on arrakis at `709a80ed`. 31,435 first pushes, eight runs each. Results `$NAMO_SCRATCH/hidden_physics/flip_check_1push_v1/results/`, summary `report.{txt,json}` from `scripts/hidden_physics/report_flip_check.py`.

## Result

Openers that stop opening (share of the frozen run's openers), and problems left with no first push that opens:

| Copy | Easy openers lost | Easy none left | Medium lost | Medium none left | Hard lost | Hard none left |
|---|---|---|---|---|---|---|
| com0 (control) | 0.0% | 0 | 0.0% | 0 | 0.4% | 1 |
| com20 | 2.0% | 0 | 5.2% | 1 | 21.7% | 15 |
| com40 | 3.8% | 1 | 7.9% | 0 | 30.2% | 23 |
| com60 | 5.6% | 1 | 10.8% | 1 | 37.6% | 27 |
| mu05 | 3.8% | 1 | 5.7% | 1 | 25.6% | 14 |
| mu10 (control) | 0 | 0 | 0 | 0 | 0 | 0 |
| mu15 | 7.9% | 0 | 27.6% | 17 | 69.0% | 61 |

Problems with any change: com20 66/79/65, com40 77/82/80, com60 81/88/86, mu05 80/89/90, mu15 80/93/99 (easy/medium/hard, of 100). The frozen rerun has 6,416 / 2,272 / 258 openers among 10,950 / 11,975 / 8,510 first pushes (the certificate: 6,415 / 2,275 / 255).

The simulator feels the centre of mass. The study's worry holds for the typical push and fails for the tail: the median pushed block lands 0.6-3.8 mm and 0.2-1.1 degrees from the frozen run, but the 90th percentile is 5-25 mm and 1.7-12.8 degrees at com20-com60, and that tail flips openings. The effect grows with the offset on every tier.

Hard problems carry it. A hard problem has 2.6 openers on average, so losing a few leaves none: at com40, 23 of 100 hard problems have no one-push solution. Shifts also create openers (166 easy, 197 medium, 83 hard at com40), so hidden physics reshuffles which pushes work rather than only removing them.

Friction 1.5 is the harshest copy by far: 61 of 100 hard and 17 of 100 medium problems lose every opener. Whether 1.5 is a plausible real value is Dhruv's call; today's 1.0 was never measured on the real blocks.

Controls. mu10 matches the frozen scene bit for bit on every push. com0 changes 3/1/1 problems, the chaos floor of a 1e-18 inertia difference (one hard problem lost its only opener to it). The frozen rerun disagrees with the certificate's opener count on 5/7/3 problems, the known gap between Tri-An's build and ours. The "new opener" column of the report is zero by construction here: every one-push problem has an opener in the frozen scene.

## Open with Dhruv

Friction range (0.5/1.5 or narrower), whether car-on-block friction should vary too, whether to build a mixed world (each block its own offset and friction), and the SPAR-Policy runs on these copies (proposed: registered `hy5u-no-family-local-edge-keyhole600-1mm-v1` seeds 1-3 and Random, MORE's network-only loop `ppn`, no-op guard on, up to 10 executed pushes). Testset v3 copies come after the 600.
