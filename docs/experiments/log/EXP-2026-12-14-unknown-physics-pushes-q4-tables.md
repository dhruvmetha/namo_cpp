# EXP-2026-12-14 Q4 tables: identify-then-plan against the nominal-belief planner

Full per-row output of `scripts/hidden_physics/q4_report.py --table` for [the card](EXP-2026-12-14-unknown-physics-pushes.md), Q4. Closed-loop runs of `closed_loop.py` (`ea338bdd`), all 600 problems, 10 executed pushes, run 2026-12-14 on Amarel with five problems on westeros. Raw outputs `$NAMO_SCRATCH/hidden_physics/closed_loop_v2/<family>/`, tables `q4_v2/<family>_table.md`.

Both arms are searches with a believed simulator. Baseline = the nominal-belief planner at the control level, which is the planner in the frozen scene. Success = opened within 10 pushes, %. Mean pushes counts an unsolved run at 10; median is over solved runs. Solved within k pushes is given at k = 1, 2, 3, 5, 10, identify first. Identify gave up = runs where identify stopped because no push opens any believed level within two pushes, with how many of those the two-push oracle solves in that world and how many the nominal-belief planner solved. Rule 2c: holds if identify wins back at least half of the nominal-belief planner's loss (baseline to world) in success or mean pushes; tested only where that loss reaches rule 2a's thresholds (10 points with sign test p < 0.01, or 1 push), otherwise "under 2a". Each verdict shows the loss as (success points, mean pushes). The oracle-solvable column restricts to problems the two-push oracle solves in that world (n given); the last column uses all problems. Immovable rows show pushes spent before stopping and how many runs stopped before the budget.

## Door objects' mass (0.1 kg control; 1.0 kg creep-only; 5.0 kg immovable, reported apart)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 1665, 'gave_up': 1334, 'gave up, oracle-solvable': 8, 'gave up, nominal solved': 92, 'gave up, either': 99, 'pool_empty': 1}; nominal {'opened': 1431, 'gave_up': 383, 'budget': 1184, 'pool_empty': 2}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   dm010 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 100 / 1.00 / 1 | 99 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push easy   dm020 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 98 / 1.74 / 1 | 100 100 100 100 100 vs 62 85 94 97 98 | 0 (0, 0) | under 2a (-2 pts, +0.74) (n=100) | under 2a (-2 pts, +0.74) |
| 1-push easy   dm030 | 100 | 100 / 1.00 | 100 / 1.02 / 1 | 98 / 2.29 / 1 | 98 100 100 100 100 vs 51 71 81 91 98 | 0 (0, 0) | holds (-2 pts, +1.29) (n=100) | holds (-2 pts, +1.29) |
| 1-push easy   dm050 | 100 | 100 / 1.00 | 100 / 1.13 / 1 | 88 / 3.75 / 2 | 87 100 100 100 100 vs 19 50 63 79 88 | 0 (0, 0) | holds (-12 pts, +2.75) (n=100) | holds (-12 pts, +2.75) |
| 1-push easy   dm100 | 100 | 100 / 1.00 | 89 / 2.35 / 1 | 54 / 7.42 / 5 | 60 82 89 89 89 vs 3 12 17 33 54 | 11 (0, 0) | holds (-37 pts, +5.96) (n=83) | holds (-46 pts, +6.42) |
| 1-push easy   dm500 | 100 | immovable | spent 1.02 | spent 9.85 | | stopped early 100 vs 3 | 2c holds | |
| 1-push medium dm010 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium dm020 | 100 | 100 / 1.00 | 99 / 1.30 / 1 | 91 / 2.90 / 2 | 78 99 99 99 99 vs 16 66 85 90 91 | 1 (1, 0) | holds (-9 pts, +1.90) (n=100) | holds (-9 pts, +1.90) |
| 1-push medium dm030 | 100 | 100 / 1.00 | 99 / 1.40 / 1 | 86 / 4.08 / 3 | 68 99 99 99 99 vs 10 39 63 76 86 | 1 (0, 1) | holds (-14 pts, +3.03) (n=99) | holds (-14 pts, +3.08) |
| 1-push medium dm050 | 100 | 100 / 1.00 | 99 / 1.86 / 2 | 72 / 6.14 / 4 | 39 82 99 99 99 vs 5 11 26 50 72 | 1 (0, 0) | holds (-26 pts, +4.72) (n=82) | holds (-28 pts, +5.14) |
| 1-push medium dm100 | 100 | 100 / 1.00 | 42 / 6.60 / 2 | 19 / 9.22 / 6 | 11 35 42 42 42 vs 0 4 4 9 19 | 58 (0, 2) | holds (-56 pts, +6.94) (n=36) | fails (-81 pts, +8.22) |
| 1-push medium dm500 | 100 | immovable | spent 1.00 | spent 9.94 | | stopped early 100 vs 1 | 2c holds | |
| 1-push hard   dm010 | 100 | 100 / 1.00 | 99 / 1.28 / 1 | 100 / 1.00 / 1 | 80 99 99 99 99 vs 100 100 100 100 100 | 1 (1, 1) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push hard   dm020 | 100 | 100 / 1.00 | 97 / 2.03 / 2 | 91 / 3.37 / 2 | 21 97 97 97 97 vs 12 57 71 84 91 | 3 (2, 0) | holds (-8 pts, +2.30) (n=99) | holds (-9 pts, +2.37) |
| 1-push hard   dm030 | 100 | 100 / 1.00 | 96 / 2.26 / 2 | 88 / 4.55 / 3 | 11 91 96 96 96 vs 4 20 53 73 88 | 4 (1, 0) | holds (-10 pts, +3.36) (n=94) | holds (-12 pts, +3.55) |
| 1-push hard   dm050 | 100 | 100 / 1.00 | 90 / 3.11 / 2 | 64 / 7.18 / 5.5 | 6 53 90 90 90 vs 3 7 15 32 64 | 10 (0, 1) | holds (-29 pts, +5.65) (n=66) | holds (-36 pts, +6.18) |
| 1-push hard   dm100 | 100 | 100 / 1.00 | 16 / 8.75 / 2 | 12 / 9.48 / 5.5 | 4 9 16 16 16 vs 1 1 4 6 12 | 84 (0, 4) | holds (-22 pts, +4.11) (n=9) | fails (-88 pts, +8.48) |
| 1-push hard   dm500 | 100 | immovable | spent 1.01 | spent 10.00 | | stopped early 100 vs 0 | 2c holds | |
| 2-push easy   dm010 | 100 | 100 / 2.00 | 100 / 2.01 / 2 | 100 / 2.00 / 2 | 0 99 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push easy   dm020 | 100 | 100 / 2.00 | 98 / 2.16 / 2 | 87 / 4.60 / 4 | 3 95 98 98 98 vs 0 11 42 77 87 | 2 (0, 1) | holds (-12 pts, +2.52) (n=96) | holds (-13 pts, +2.60) |
| 2-push easy   dm030 | 100 | 100 / 2.00 | 96 / 2.46 / 2 | 78 / 6.21 / 5 | 3 79 96 96 96 vs 0 5 21 45 78 | 4 (1, 1) | holds (-20 pts, +3.98) (n=84) | holds (-22 pts, +4.21) |
| 2-push easy   dm050 | 100 | 100 / 2.00 | 59 / 5.63 / 3 | 43 / 8.58 / 6 | 0 24 59 59 59 vs 0 1 3 11 43 | 41 (1, 13) | holds (-39 pts, +5.32) (n=31) | fails (-57 pts, +6.58) |
| 2-push easy   dm100 | 100 | 100 / 2.00 | 7 / 9.48 / 3 | 1 / 9.98 / 8 | 0 3 7 7 7 vs 0 0 0 0 1 | 92 (0, 0) | holds (-75 pts, +7.50) (n=4) | fails (-99 pts, +7.98) |
| 2-push easy   dm500 | 100 | immovable | spent 1.01 | spent 9.54 | | stopped early 100 vs 7 | 2c holds | |
| 2-push medium dm010 | 100 | 100 / 2.00 | 99 / 2.10 / 2 | 100 / 2.00 / 2 | 0 97 99 99 99 vs 0 100 100 100 100 | 1 (1, 1) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push medium dm020 | 100 | 100 / 2.00 | 95 / 2.63 / 2 | 88 / 5.17 / 4 | 1 71 95 95 95 vs 0 5 33 65 88 | 5 (0, 2) | holds (-8 pts, +2.64) (n=77) | holds (-12 pts, +3.17) |
| 2-push medium dm030 | 100 | 100 / 2.00 | 76 / 4.32 / 3 | 71 / 6.92 / 5 | 0 36 76 76 76 vs 0 1 9 42 71 | 24 (0, 14) | holds (-28 pts, +3.96) (n=46) | holds (-29 pts, +4.92) |
| 2-push medium dm050 | 100 | 100 / 2.00 | 39 / 7.21 / 3 | 37 / 8.91 / 7 | 0 6 39 39 39 vs 0 0 2 8 37 | 61 (0, 14) | holds (-67 pts, +6.00) (n=12) | fails (-63 pts, +6.91) |
| 2-push medium dm100 | 100 | 100 / 2.00 | 1 / 9.92 / 2 | 0 / 10.00 / nan | 0 1 1 1 1 vs 0 0 0 0 0 | 99 (0, 0) | holds (-100 pts, +8.00) (n=1) | fails (-100 pts, +8.00) |
| 2-push medium dm500 | 100 | immovable | spent 1.03 | spent 8.32 | | stopped early 100 vs 34 | 2c holds | |
| 2-push hard   dm010 | 100 | 99 / 2.08 | 93 / 2.61 / 2 | 99 / 2.08 / 2 | 0 88 93 93 93 vs 0 99 99 99 99 | 7 (7, 7) | under 2a (-0 pts, +0.00) (n=99) | under 2a (-0 pts, +0.00) |
| 2-push hard   dm020 | 100 | 99 / 2.08 | 86 / 3.72 / 3 | 75 / 5.98 / 4 | 0 28 85 86 86 vs 0 6 20 59 75 | 14 (1, 2) | holds (-25 pts, +3.14) (n=36) | holds (-24 pts, +3.90) |
| 2-push hard   dm030 | 100 | 99 / 2.08 | 58 / 5.75 / 3 | 57 / 7.59 / 5 | 0 19 58 58 58 vs 0 2 8 30 57 | 42 (1, 17) | holds (-33 pts, +3.96) (n=27) | fails (-42 pts, +5.51) |
| 2-push hard   dm050 | 100 | 99 / 2.08 | 18 / 8.68 / 3 | 29 / 9.25 / 8 | 0 6 18 18 18 vs 0 0 2 5 29 | 82 (0, 19) | holds (-43 pts, +4.86) (n=7) | fails (-70 pts, +7.17) |
| 2-push hard   dm100 | 100 | 99 / 2.08 | 2 / 9.86 / 3 | 1 / 9.93 / 3 | 0 0 2 2 2 vs 0 0 1 1 1 | 98 (0, 0) | fails (-0 pts, +1.00) (n=1) | fails (-98 pts, +7.85) |
| 2-push hard   dm500 | 100 | immovable | spent 1.02 | spent 3.49 | | stopped early 100 vs 83 | 2c holds | |

## Door objects' floor friction (1.0 control)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 1728, 'gave_up': 72, 'gave up, oracle-solvable': 9, 'gave up, nominal solved': 17, 'gave up, either': 25}; nominal {'opened': 1608, 'gave_up': 179, 'pool_empty': 1, 'budget': 12}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   df05 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.23 / 1 | 99 100 100 100 100 vs 93 95 97 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.23) (n=100) | under 2a (-1 pts, +0.23) |
| 1-push easy   df10 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 100 / 1.00 / 1 | 99 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push easy   df15 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 98 / 1.61 / 1 | 99 100 100 100 100 vs 68 88 95 98 98 | 0 (0, 0) | under 2a (-2 pts, +0.61) (n=100) | under 2a (-2 pts, +0.61) |
| 1-push easy   df20 | 100 | 100 / 1.00 | 100 / 1.02 / 1 | 99 / 1.67 / 1 | 98 100 100 100 100 vs 64 84 94 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.67) (n=100) | under 2a (-1 pts, +0.67) |
| 1-push medium df05 | 100 | 100 / 1.00 | 99 / 1.10 / 1 | 98 / 1.43 / 1 | 98 99 99 99 99 vs 84 91 95 98 98 | 1 (0, 0) | under 2a (-1 pts, +0.34) (n=99) | under 2a (-2 pts, +0.43) |
| 1-push medium df10 | 100 | 100 / 1.00 | 100 / 1.02 / 1 | 100 / 1.00 / 1 | 98 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium df15 | 100 | 100 / 1.00 | 100 / 1.20 / 1 | 93 / 2.44 / 2 | 80 100 100 100 100 vs 29 79 91 93 93 | 0 (0, 0) | holds (-7 pts, +1.44) (n=100) | holds (-7 pts, +1.44) |
| 1-push medium df20 | 100 | 100 / 1.00 | 100 / 1.31 / 1 | 94 / 2.80 / 2 | 69 100 100 100 100 vs 18 60 86 92 94 | 0 (0, 0) | holds (-6 pts, +1.80) (n=100) | holds (-6 pts, +1.80) |
| 1-push hard   df05 | 100 | 100 / 1.00 | 99 / 1.27 / 1 | 96 / 1.90 / 1 | 81 99 99 99 99 vs 74 82 89 93 96 | 1 (0, 0) | under 2a (-3 pts, +0.82) (n=99) | under 2a (-4 pts, +0.90) |
| 1-push hard   df10 | 100 | 100 / 1.00 | 100 / 1.21 / 1 | 100 / 1.00 / 1 | 79 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push hard   df15 | 100 | 100 / 1.00 | 100 / 1.70 / 2 | 91 / 2.86 / 2 | 30 100 100 100 100 vs 13 69 88 90 91 | 0 (0, 0) | holds (-9 pts, +1.86) (n=100) | holds (-9 pts, +1.86) |
| 1-push hard   df20 | 100 | 100 / 1.00 | 98 / 2.00 / 2 | 94 / 3.12 / 3 | 17 97 98 98 98 vs 9 46 81 91 94 | 2 (2, 0) | holds (-6 pts, +2.12) (n=100) | holds (-6 pts, +2.12) |
| 2-push easy   df05 | 100 | 100 / 2.00 | 95 / 2.20 / 2 | 89 / 3.42 / 2 | 25 90 95 95 95 vs 0 69 76 85 89 | 5 (1, 0) | holds (-7 pts, +1.15) (n=96) | holds (-11 pts, +1.42) |
| 2-push easy   df10 | 100 | 100 / 2.00 | 100 / 2.02 / 2 | 100 / 2.00 / 2 | 0 98 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push easy   df15 | 100 | 100 / 2.00 | 100 / 1.99 / 2 | 93 / 3.74 / 3 | 2 99 100 100 100 vs 0 14 65 90 93 | 0 (0, 0) | holds (-7 pts, +1.74) (n=100) | holds (-7 pts, +1.74) |
| 2-push easy   df20 | 100 | 100 / 2.00 | 100 / 2.08 / 2 | 88 / 4.57 / 4 | 1 92 99 100 100 vs 0 10 41 79 88 | 0 (0, 0) | holds (-12 pts, +2.54) (n=96) | holds (-12 pts, +2.57) |
| 2-push medium df05 | 100 | 100 / 2.00 | 90 / 2.75 / 2 | 81 / 4.30 / 2 | 7 88 90 90 90 vs 1 44 62 76 81 | 10 (0, 1) | holds (-11 pts, +1.71) (n=89) | holds (-19 pts, +2.30) |
| 2-push medium df10 | 100 | 100 / 2.00 | 100 / 2.05 / 2 | 100 / 2.00 / 2 | 0 95 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push medium df15 | 100 | 100 / 2.00 | 97 / 2.39 / 2 | 90 / 4.18 / 3 | 0 82 97 97 97 vs 0 11 54 84 90 | 3 (0, 1) | holds (-7 pts, +1.87) (n=89) | holds (-10 pts, +2.18) |
| 2-push medium df20 | 100 | 100 / 2.00 | 94 / 2.76 / 2 | 85 / 5.15 / 4 | 0 67 93 94 94 vs 0 7 24 72 85 | 6 (0, 2) | holds (-10 pts, +2.65) (n=77) | holds (-15 pts, +3.15) |
| 2-push hard   df05 | 100 | 99 / 2.08 | 83 / 3.49 / 2 | 64 / 5.66 / 2 | 0 71 82 83 83 vs 0 34 43 54 64 | 17 (4, 2) | holds (-27 pts, +2.87) (n=83) | holds (-35 pts, +3.58) |
| 2-push hard   df10 | 100 | 99 / 2.08 | 96 / 2.48 / 2 | 99 / 2.08 / 2 | 0 80 96 96 96 vs 0 99 99 99 99 | 4 (4, 4) | under 2a (-0 pts, +0.00) (n=99) | under 2a (-0 pts, +0.00) |
| 2-push hard   df15 | 100 | 99 / 2.08 | 93 / 3.01 / 2 | 81 / 4.89 / 3 | 0 48 93 93 93 vs 0 12 42 74 81 | 7 (0, 2) | holds (-20 pts, +2.50) (n=56) | holds (-18 pts, +2.81) |
| 2-push hard   df20 | 100 | 99 / 2.08 | 80 / 4.16 / 3 | 75 / 5.77 / 4 | 0 26 78 80 80 vs 0 6 20 63 75 | 20 (2, 9) | holds (-24 pts, +3.32) (n=41) | fails (-24 pts, +3.69) |

## Door objects' car-block friction (1.0 control)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 1742, 'gave_up': 58, 'gave up, oracle-solvable': 7, 'gave up, nominal solved': 4, 'gave up, either': 11}; nominal {'opened': 1660, 'gave_up': 125, 'budget': 15}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   dc02 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.29 / 1 | 99 100 100 100 100 vs 91 93 96 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.29) (n=100) | under 2a (-1 pts, +0.29) |
| 1-push easy   dc05 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.15 / 1 | 99 100 100 100 100 vs 93 99 99 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.15) (n=100) | under 2a (-1 pts, +0.15) |
| 1-push easy   dc10 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 100 / 1.00 / 1 | 99 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push easy   dc15 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.22 / 1 | 99 100 100 100 100 vs 92 95 98 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.22) (n=100) | under 2a (-1 pts, +0.22) |
| 1-push medium dc02 | 100 | 100 / 1.00 | 99 / 1.11 / 1 | 95 / 1.63 / 1 | 97 99 99 99 99 vs 84 90 93 95 95 | 1 (0, 0) | under 2a (-4 pts, +0.55) (n=99) | under 2a (-5 pts, +0.63) |
| 1-push medium dc05 | 100 | 100 / 1.00 | 100 / 1.02 / 1 | 98 / 1.43 / 1 | 98 100 100 100 100 vs 77 96 97 98 98 | 0 (0, 0) | under 2a (-2 pts, +0.43) (n=100) | under 2a (-2 pts, +0.43) |
| 1-push medium dc10 | 100 | 100 / 1.00 | 100 / 1.02 / 1 | 100 / 1.00 / 1 | 98 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium dc15 | 100 | 100 / 1.00 | 99 / 1.10 / 1 | 99 / 1.32 / 1 | 98 99 99 99 99 vs 83 94 97 99 99 | 1 (0, 0) | under 2a (-0 pts, +0.23) (n=99) | under 2a (-1 pts, +0.32) |
| 1-push hard   dc02 | 100 | 100 / 1.00 | 98 / 1.53 / 1 | 92 / 2.69 / 1 | 64 97 98 98 98 vs 55 70 80 87 92 | 2 (0, 0) | holds (-5 pts, +1.46) (n=97) | holds (-8 pts, +1.69) |
| 1-push hard   dc05 | 100 | 100 / 1.00 | 98 / 1.48 / 1 | 96 / 1.62 / 1 | 68 98 98 98 98 vs 74 92 96 96 96 | 2 (0, 0) | under 2a (-2 pts, +0.45) (n=98) | under 2a (-4 pts, +0.62) |
| 1-push hard   dc10 | 100 | 100 / 1.00 | 100 / 1.28 / 1 | 100 / 1.00 / 1 | 72 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push hard   dc15 | 100 | 100 / 1.00 | 99 / 1.35 / 1 | 97 / 1.76 / 1 | 73 99 99 99 99 vs 72 84 91 96 97 | 1 (0, 1) | under 2a (-3 pts, +0.73) (n=99) | under 2a (-3 pts, +0.76) |
| 2-push easy   dc02 | 100 | 100 / 2.00 | 97 / 2.07 / 2 | 93 / 3.34 / 2 | 21 93 97 97 97 vs 1 58 77 87 93 | 3 (0, 1) | holds (-5 pts, +1.17) (n=95) | holds (-7 pts, +1.34) |
| 2-push easy   dc05 | 100 | 100 / 2.00 | 99 / 1.94 / 2 | 94 / 2.85 / 2 | 15 98 99 99 99 vs 1 65 90 93 94 | 1 (0, 0) | under 2a (-5 pts, +0.77) (n=98) | under 2a (-6 pts, +0.85) |
| 2-push easy   dc10 | 100 | 100 / 2.00 | 100 / 2.00 / 2 | 100 / 2.00 / 2 | 0 100 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push easy   dc15 | 100 | 100 / 2.00 | 99 / 2.03 / 2 | 97 / 2.75 / 2 | 7 97 99 99 99 vs 0 65 85 94 97 | 1 (0, 0) | under 2a (-1 pts, +0.60) (n=97) | under 2a (-3 pts, +0.75) |
| 2-push medium dc02 | 100 | 100 / 2.00 | 92 / 2.66 / 2 | 79 / 4.66 / 3 | 6 84 92 92 92 vs 0 35 54 70 79 | 8 (1, 0) | holds (-15 pts, +2.20) (n=87) | holds (-21 pts, +2.66) |
| 2-push medium dc05 | 100 | 100 / 2.00 | 100 / 1.97 / 2 | 95 / 3.18 / 2 | 4 99 100 100 100 vs 0 52 77 89 95 | 0 (0, 0) | holds (-4 pts, +1.11) (n=99) | holds (-5 pts, +1.18) |
| 2-push medium dc10 | 100 | 100 / 2.00 | 100 / 2.04 / 2 | 100 / 2.00 / 2 | 0 96 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push medium dc15 | 100 | 100 / 2.00 | 99 / 2.14 / 2 | 94 / 3.39 / 3 | 1 92 99 99 99 vs 0 42 72 90 94 | 1 (0, 0) | holds (-3 pts, +1.15) (n=93) | holds (-6 pts, +1.39) |
| 2-push hard   dc02 | 100 | 99 / 2.08 | 87 / 3.26 / 2 | 74 / 4.97 / 3 | 0 65 87 87 87 vs 0 35 51 65 74 | 13 (2, 0) | holds (-13 pts, +1.92) (n=75) | holds (-25 pts, +2.89) |
| 2-push hard   dc05 | 100 | 99 / 2.08 | 95 / 2.55 / 2 | 84 / 3.71 / 2 | 0 80 95 95 95 vs 0 52 76 83 84 | 5 (3, 0) | holds (-14 pts, +1.45) (n=87) | holds (-15 pts, +1.63) |
| 2-push hard   dc10 | 100 | 99 / 2.08 | 99 / 2.16 / 2 | 99 / 2.08 / 2 | 0 91 99 99 99 vs 0 99 99 99 99 | 1 (1, 1) | under 2a (-0 pts, +0.00) (n=99) | under 2a (-0 pts, +0.00) |
| 2-push hard   dc15 | 100 | 99 / 2.08 | 81 / 3.78 / 2 | 76 / 4.81 / 3 | 0 55 81 81 81 vs 0 26 54 72 76 | 19 (1, 2) | holds (-9 pts, +1.54) (n=65) | fails (-23 pts, +2.73) |

## Door objects' block-wall friction (1.0 control)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 1755, 'gave_up': 45, 'gave up, oracle-solvable': 12, 'gave up, nominal solved': 1, 'gave up, either': 13}; nominal {'opened': 1658, 'gave_up': 131, 'budget': 11}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   dw02 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.01 / 1 | 100 100 100 100 100 vs 99 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.01) (n=100) | under 2a (-0 pts, +0.01) |
| 1-push easy   dw05 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.01 / 1 | 100 100 100 100 100 vs 99 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.01) (n=100) | under 2a (-0 pts, +0.01) |
| 1-push easy   dw10 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push easy   dw15 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.03 / 1 | 100 100 100 100 100 vs 97 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.03) (n=100) | under 2a (-0 pts, +0.03) |
| 1-push medium dw02 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 98 / 1.30 / 1 | 99 100 100 100 100 vs 94 97 97 97 98 | 0 (0, 0) | under 2a (-2 pts, +0.30) (n=100) | under 2a (-2 pts, +0.30) |
| 1-push medium dw05 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 99 / 1.16 / 1 | 100 100 100 100 100 vs 94 98 98 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.16) (n=100) | under 2a (-1 pts, +0.16) |
| 1-push medium dw10 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium dw15 | 100 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.22 / 1 | 99 100 100 100 100 vs 88 98 98 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.22) (n=100) | under 2a (-1 pts, +0.22) |
| 1-push hard   dw02 | 100 | 100 / 1.00 | 99 / 1.21 / 1 | 95 / 2.01 / 1 | 87 99 99 99 99 vs 72 82 88 92 95 | 1 (0, 0) | under 2a (-4 pts, +0.93) (n=99) | holds (-5 pts, +1.01) |
| 1-push hard   dw05 | 100 | 100 / 1.00 | 100 / 1.16 / 1 | 98 / 1.49 / 1 | 85 99 100 100 100 vs 79 89 95 98 98 | 0 (0, 0) | under 2a (-1 pts, +0.40) (n=99) | under 2a (-2 pts, +0.49) |
| 1-push hard   dw10 | 100 | 100 / 1.00 | 100 / 1.14 / 1 | 100 / 1.00 / 1 | 86 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push hard   dw15 | 100 | 100 / 1.00 | 100 / 1.31 / 1 | 98 / 1.67 / 1 | 69 100 100 100 100 vs 64 89 96 97 98 | 0 (0, 0) | under 2a (-2 pts, +0.67) (n=100) | under 2a (-2 pts, +0.67) |
| 2-push easy   dw02 | 100 | 100 / 2.00 | 97 / 2.00 / 2 | 89 / 3.20 / 2 | 26 95 97 97 97 vs 2 74 81 86 89 | 3 (0, 0) | under 2a (-7 pts, +0.92) (n=95) | holds (-11 pts, +1.20) |
| 2-push easy   dw05 | 100 | 100 / 2.00 | 99 / 2.01 / 2 | 96 / 2.72 / 2 | 11 95 99 99 99 vs 0 77 85 94 96 | 1 (0, 1) | under 2a (-4 pts, +0.70) (n=98) | under 2a (-4 pts, +0.72) |
| 2-push easy   dw10 | 100 | 100 / 2.00 | 100 / 2.06 / 2 | 100 / 2.00 / 2 | 0 94 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push easy   dw15 | 100 | 100 / 2.00 | 100 / 2.07 / 2 | 97 / 2.76 / 2 | 0 93 100 100 100 vs 0 66 82 95 97 | 0 (0, 0) | under 2a (-3 pts, +0.76) (n=100) | under 2a (-3 pts, +0.76) |
| 2-push medium dw02 | 100 | 100 / 2.00 | 97 / 2.06 / 2 | 83 / 4.00 / 2 | 22 93 97 97 97 vs 5 56 69 76 83 | 3 (1, 0) | holds (-15 pts, +1.89) (n=97) | holds (-17 pts, +2.00) |
| 2-push medium dw05 | 100 | 100 / 2.00 | 99 / 2.02 / 2 | 95 / 3.09 / 2 | 6 99 99 99 99 vs 0 71 82 87 95 | 1 (0, 0) | holds (-4 pts, +1.02) (n=99) | holds (-5 pts, +1.09) |
| 2-push medium dw10 | 100 | 100 / 2.00 | 100 / 2.03 / 2 | 100 / 2.00 / 2 | 0 97 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push medium dw15 | 100 | 100 / 2.00 | 99 / 2.28 / 2 | 96 / 3.28 / 2.5 | 0 79 99 99 99 vs 0 48 72 90 96 | 1 (0, 0) | holds (-3 pts, +1.18) (n=95) | holds (-4 pts, +1.28) |
| 2-push hard   dw02 | 100 | 99 / 2.08 | 79 / 3.73 / 2 | 51 / 6.27 / 2 | 7 69 77 79 79 vs 4 38 44 46 51 | 21 (9, 0) | holds (-40 pts, +3.59) (n=82) | holds (-48 pts, +4.19) |
| 2-push hard   dw05 | 100 | 99 / 2.08 | 91 / 2.90 / 2 | 71 / 4.77 / 2 | 1 73 90 91 91 vs 1 50 60 68 71 | 9 (1, 0) | holds (-19 pts, +1.96) (n=85) | holds (-28 pts, +2.69) |
| 2-push hard   dw10 | 100 | 99 / 2.08 | 99 / 2.27 / 2 | 99 / 2.08 / 2 | 0 82 98 99 99 vs 0 99 99 99 99 | 1 (1, 1) | under 2a (-0 pts, +0.00) (n=99) | under 2a (-0 pts, +0.00) |
| 2-push hard   dw15 | 100 | 99 / 2.08 | 95 / 2.71 / 2 | 93 / 3.35 / 2 | 1 66 93 95 95 vs 0 57 71 88 93 | 5 (1, 0) | under 2a (-3 pts, +0.64) (n=78) | holds (-6 pts, +1.27) |

## Door objects' block-block friction (1.0 control)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 1787, 'gave_up': 13, 'gave up, oracle-solvable': 1, 'gave up, nominal solved': 1, 'gave up, either': 2}; nominal {'opened': 1776, 'gave_up': 24}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   db02 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.03 / 1 | 100 100 100 100 100 vs 98 99 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.03) (n=100) | under 2a (-0 pts, +0.03) |
| 1-push easy   db05 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 99 / 1.09 / 1 | 100 100 100 100 100 vs 99 99 99 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.09) (n=100) | under 2a (-1 pts, +0.09) |
| 1-push easy   db10 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push easy   db15 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium db02 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.05 / 1 | 100 100 100 100 100 vs 95 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.05) (n=100) | under 2a (-0 pts, +0.05) |
| 1-push medium db05 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.04 / 1 | 100 100 100 100 100 vs 96 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.04) (n=100) | under 2a (-0 pts, +0.04) |
| 1-push medium db10 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.00 / 1 | 100 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push medium db15 | 100 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.02 / 1 | 100 100 100 100 100 vs 98 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.02) (n=100) | under 2a (-0 pts, +0.02) |
| 1-push hard   db02 | 100 | 100 / 1.00 | 99 / 1.18 / 1 | 98 / 1.30 / 1 | 91 98 99 99 99 vs 91 94 97 98 98 | 1 (0, 0) | under 2a (-1 pts, +0.19) (n=98) | under 2a (-2 pts, +0.30) |
| 1-push hard   db05 | 100 | 100 / 1.00 | 99 / 1.15 / 1 | 99 / 1.16 / 1 | 93 99 99 99 99 vs 93 98 99 99 99 | 1 (0, 0) | under 2a (-0 pts, +0.07) (n=99) | under 2a (-1 pts, +0.16) |
| 1-push hard   db10 | 100 | 100 / 1.00 | 100 / 1.03 / 1 | 100 / 1.00 / 1 | 97 100 100 100 100 vs 100 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 1-push hard   db15 | 100 | 100 / 1.00 | 100 / 1.04 / 1 | 99 / 1.11 / 1 | 96 100 100 100 100 vs 97 99 99 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.11) (n=100) | under 2a (-1 pts, +0.11) |
| 2-push easy   db02 | 100 | 100 / 2.00 | 100 / 2.00 / 2 | 99 / 2.20 / 2 | 0 100 100 100 100 vs 0 90 97 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.20) (n=100) | under 2a (-1 pts, +0.20) |
| 2-push easy   db05 | 100 | 100 / 2.00 | 100 / 2.00 / 2 | 100 / 2.05 / 2 | 0 100 100 100 100 vs 0 95 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.05) (n=100) | under 2a (-0 pts, +0.05) |
| 2-push easy   db10 | 100 | 100 / 2.00 | 100 / 2.00 / 2 | 100 / 2.00 / 2 | 0 100 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push easy   db15 | 100 | 100 / 2.00 | 100 / 2.00 / 2 | 100 / 2.06 / 2 | 0 100 100 100 100 vs 0 94 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.06) (n=100) | under 2a (-0 pts, +0.06) |
| 2-push medium db02 | 100 | 100 / 2.00 | 96 / 2.32 / 2 | 96 / 2.40 / 2 | 0 96 96 96 96 vs 0 90 95 96 96 | 4 (1, 1) | under 2a (-2 pts, +0.22) (n=97) | under 2a (-4 pts, +0.40) |
| 2-push medium db05 | 100 | 100 / 2.00 | 100 / 2.01 / 2 | 99 / 2.17 / 2 | 0 99 100 100 100 vs 0 94 97 98 99 | 0 (0, 0) | under 2a (-1 pts, +0.17) (n=100) | under 2a (-1 pts, +0.17) |
| 2-push medium db10 | 100 | 100 / 2.00 | 100 / 2.01 / 2 | 100 / 2.00 / 2 | 0 99 100 100 100 vs 0 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.00) (n=100) | under 2a (-0 pts, +0.00) |
| 2-push medium db15 | 100 | 100 / 2.00 | 100 / 2.03 / 2 | 100 / 2.10 / 2 | 0 98 99 100 100 vs 0 96 98 99 100 | 0 (0, 0) | under 2a (-0 pts, +0.10) (n=100) | under 2a (-0 pts, +0.10) |
| 2-push hard   db02 | 100 | 99 / 2.08 | 97 / 2.33 / 2 | 93 / 2.68 / 2 | 0 88 97 97 97 vs 0 83 91 93 93 | 3 (0, 0) | under 2a (-4 pts, +0.43) (n=93) | under 2a (-6 pts, +0.60) |
| 2-push hard   db05 | 100 | 99 / 2.08 | 97 / 2.27 / 2 | 97 / 2.35 / 2 | 0 94 97 97 97 vs 0 88 95 97 97 | 3 (0, 0) | under 2a (-0 pts, +0.08) (n=95) | under 2a (-2 pts, +0.27) |
| 2-push hard   db10 | 100 | 99 / 2.08 | 98 / 2.17 / 2 | 99 / 2.08 / 2 | 0 97 98 98 98 vs 0 99 99 99 99 | 2 (1, 1) | under 2a (-0 pts, +0.00) (n=99) | under 2a (-0 pts, +0.00) |
| 2-push hard   db15 | 100 | 99 / 2.08 | 99 / 2.12 / 2 | 97 / 2.31 / 2 | 0 95 99 99 99 vs 0 93 95 97 97 | 1 (0, 0) | under 2a (-1 pts, +0.14) (n=97) | under 2a (-2 pts, +0.23) |

## Whole-scene mass, 10 worlds pooled; candidates are the door-mass levels (wrong model class); split by whether a door object drew 5 kg

Stop reasons over every non-control world, tier and horizon. identify {'opened': 4534, 'gave_up': 1381, 'gave up, oracle-solvable': 132, 'gave up, nominal solved': 247, 'gave up, either': 311, 'budget': 85}; nominal {'opened': 4231, 'budget': 1195, 'gave_up': 569, 'pool_empty': 5}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   door immovable | 135 | immovable | spent 1.02 | spent 7.37 | | stopped early 135 vs 43 | 2c holds | |
| 1-push easy   door movable | 865 | 100 / 1.00 | 99 / 1.17 / 1 | 96 / 2.30 / 1 | 93 98 99 99 99 vs 58 75 83 90 96 | 7 (7, 6) | holds (-4 pts, +1.29) (n=864) | holds (-4 pts, +1.30) |
| 1-push medium door immovable | 179 | immovable | spent 1.20 | spent 7.41 | | stopped early 178 vs 64 | 2c holds | |
| 1-push medium door movable | 821 | 100 / 1.00 | 97 / 1.71 / 1 | 87 / 3.63 / 2 | 66 90 95 96 97 vs 34 53 67 77 87 | 15 (5, 5) | holds (-11 pts, +2.31) (n=772) | holds (-13 pts, +2.63) |
| 1-push hard   door immovable | 140 | immovable | spent 1.31 | spent 8.44 | | stopped early 139 vs 27 | 2c holds | |
| 1-push hard   door movable | 860 | 100 / 1.00 | 90 / 2.78 / 2 | 82 / 4.30 / 2 | 27 75 86 89 90 vs 30 44 56 69 82 | 70 (18, 18) | holds (-11 pts, +2.59) (n=738) | fails (-18 pts, +3.30) |
| 2-push easy   door immovable | 141 | immovable | spent 1.99 | spent 8.92 | | stopped early 130 vs 24 | 2c holds | |
| 2-push easy   door movable | 859 | 100 / 2.00 | 85 / 3.37 / 2 | 74 / 5.38 / 3 | 1 68 83 85 85 vs 0 32 43 58 74 | 118 (8, 34) | holds (-13 pts, +2.27) (n=652) | holds (-26 pts, +3.38) |
| 2-push medium door immovable | 147 | immovable | spent 1.88 | spent 8.22 | | stopped early 137 vs 53 | 2c holds | |
| 2-push medium door movable | 853 | 100 / 2.00 | 76 / 4.32 / 2 | 72 / 5.77 / 3 | 0 49 71 74 76 vs 0 24 36 54 72 | 194 (8, 62) | holds (-12 pts, +2.05) (n=508) | fails (-28 pts, +3.77) |
| 2-push hard   door immovable | 142 | immovable | spent 1.72 | spent 4.02 | | stopped early 133 vs 110 | 2c holds | |
| 2-push hard   door movable | 858 | 99 / 2.05 | 63 / 5.39 / 2 | 66 / 6.16 / 4 | 0 32 58 62 63 vs 0 24 32 50 66 | 308 (26, 91) | fails (-9 pts, +1.40) (n=352) | fails (-34 pts, +4.11) |

## Whole-scene car-block friction, 10 worlds pooled; candidates are the door car-friction levels (wrong model class)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 5838, 'gave_up': 159, 'gave up, oracle-solvable': 23, 'gave up, nominal solved': 11, 'gave up, either': 32, 'budget': 3}; nominal {'opened': 5661, 'gave_up': 300, 'budget': 39}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   all | 1000 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.11 / 1 | 99 100 100 100 100 vs 96 98 99 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.11) (n=1000) | under 2a (-1 pts, +0.11) |
| 1-push medium all | 1000 | 100 / 1.00 | 100 / 1.06 / 1 | 98 / 1.35 / 1 | 98 100 100 100 100 vs 86 95 97 98 98 | 5 (0, 0) | under 2a (-2 pts, +0.30) (n=995) | under 2a (-2 pts, +0.35) |
| 1-push hard   all | 1000 | 100 / 1.00 | 99 / 1.40 / 1 | 96 / 1.73 / 1 | 69 98 99 99 99 vs 76 86 92 95 96 | 11 (0, 2) | under 2a (-2 pts, +0.61) (n=985) | under 2a (-4 pts, +0.73) |
| 2-push easy   all | 1000 | 100 / 2.00 | 98 / 2.05 / 2 | 96 / 2.77 / 2 | 11 96 98 98 98 vs 1 71 88 93 96 | 16 (0, 1) | under 2a (-3 pts, +0.63) (n=973) | under 2a (-4 pts, +0.77) |
| 2-push medium all | 1000 | 100 / 2.00 | 97 / 2.25 / 2 | 92 / 3.25 / 2 | 2 92 97 97 97 vs 0 60 76 88 92 | 26 (3, 0) | holds (-5 pts, +1.03) (n=949) | holds (-8 pts, +1.25) |
| 2-push hard   all | 1000 | 99 / 2.08 | 90 / 3.00 / 2 | 84 / 3.79 / 2 | 0 73 89 90 90 vs 0 55 72 81 84 | 101 (20, 8) | under 2a (-7 pts, +1.00) (n=832) | fails (-15 pts, +1.71) |

## Whole-scene block-wall friction, 10 worlds pooled; candidates are the door wall-friction levels (wrong model class)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 5871, 'gave_up': 129, 'gave up, oracle-solvable': 41, 'gave up, nominal solved': 9, 'gave up, either': 45}; nominal {'opened': 5645, 'gave_up': 331, 'budget': 24}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   all | 1000 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.01 / 1 | 100 100 100 100 100 vs 99 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.01) (n=1000) | under 2a (-0 pts, +0.01) |
| 1-push medium all | 1000 | 100 / 1.00 | 100 / 1.01 / 1 | 99 / 1.17 / 1 | 99 100 100 100 100 vs 94 98 98 99 99 | 0 (0, 0) | under 2a (-1 pts, +0.17) (n=1000) | under 2a (-1 pts, +0.17) |
| 1-push hard   all | 1000 | 100 / 1.00 | 100 / 1.22 / 1 | 98 / 1.56 / 1 | 81 100 100 100 100 vs 78 90 94 96 98 | 4 (0, 0) | under 2a (-2 pts, +0.52) (n=995) | under 2a (-2 pts, +0.56) |
| 2-push easy   all | 1000 | 100 / 2.00 | 99 / 2.09 / 2 | 96 / 2.66 / 2 | 8 92 98 99 99 vs 0 78 87 94 96 | 12 (2, 4) | under 2a (-3 pts, +0.57) (n=980) | under 2a (-4 pts, +0.66) |
| 2-push medium all | 1000 | 100 / 2.00 | 98 / 2.17 / 2 | 94 / 3.11 / 2 | 8 91 98 98 98 vs 1 68 81 88 94 | 20 (4, 3) | under 2a (-5 pts, +0.99) (n=970) | holds (-6 pts, +1.11) |
| 2-push hard   all | 1000 | 99 / 2.08 | 91 / 2.96 / 2 | 78 / 4.19 / 2 | 2 72 88 90 91 vs 1 59 67 75 78 | 93 (35, 2) | holds (-15 pts, +1.55) (n=861) | holds (-21 pts, +2.11) |

## Whole-scene block-block friction, 10 worlds pooled; candidates are the door block-block levels (wrong model class)

Stop reasons over every non-control world, tier and horizon. identify {'opened': 5949, 'gave_up': 50, 'gave up, oracle-solvable': 19, 'gave up, nominal solved': 13, 'gave up, either': 21, 'budget': 1}; nominal {'opened': 5932, 'gave_up': 68}.

| row | n | baseline success / mean | identify success / mean / median | nominal success / mean / median | solved within 1, 2, 3, 5, 10 pushes (%), identify vs nominal | identify gave up (oracle-solvable, nominal solved) | rule 2c, oracle-solvable | rule 2c, all problems |
|---|---|---|---|---|---|---|---|---|
| 1-push easy   all | 1000 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.03 / 1 | 100 100 100 100 100 vs 99 99 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.03) (n=1000) | under 2a (-0 pts, +0.03) |
| 1-push medium all | 1000 | 100 / 1.00 | 100 / 1.00 / 1 | 100 / 1.03 / 1 | 100 100 100 100 100 vs 97 100 100 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.03) (n=1000) | under 2a (-0 pts, +0.03) |
| 1-push hard   all | 1000 | 100 / 1.00 | 100 / 1.09 / 1 | 99 / 1.13 / 1 | 94 99 100 100 100 vs 95 99 99 99 99 | 4 (0, 0) | under 2a (-1 pts, +0.09) (n=994) | under 2a (-1 pts, +0.13) |
| 2-push easy   all | 1000 | 100 / 2.00 | 100 / 2.00 / 2 | 100 / 2.09 / 2 | 0 100 100 100 100 vs 0 94 99 100 100 | 0 (0, 0) | under 2a (-0 pts, +0.09) (n=1000) | under 2a (-0 pts, +0.09) |
| 2-push medium all | 1000 | 100 / 2.00 | 98 / 2.15 / 2 | 99 / 2.19 / 2 | 0 96 98 98 98 vs 0 94 97 98 99 | 14 (5, 5) | under 2a (-0 pts, +0.13) (n=991) | under 2a (-1 pts, +0.19) |
| 2-push hard   all | 1000 | 99 / 2.08 | 97 / 2.33 / 2 | 96 / 2.43 / 2 | 0 91 96 97 97 vs 0 90 94 95 96 | 32 (14, 8) | under 2a (-2 pts, +0.22) (n=958) | under 2a (-3 pts, +0.35) |
