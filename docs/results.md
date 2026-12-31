# Results

The full results table from the README, with the CP3 run 3 write-up and the CPU re-rollout note.

## Results table

| Stage | Setting (n) | Measure | Replay / BC | Trained / robust |
| --- | --- | --- | --- | --- |
| CP1 | log replay (2,000) | collision, off-road, progress | 16 (0.80%), 15 (0.75%), 1.000 | — |
| CP1 | IDM (2,000) | collision, off-road, progress | 51 (2.55%), 15 (0.75%), 0.988 | — |
| CP1 | BC (2,000) | collision, off-road, progress | 35 (1.75%), 51 (2.55%), 0.983 | — |
| CP2 | BC ego (997) | planner-at-fault collision | 6 (0.60%) | 108 (10.83%) |
| CP2 | BC ego (997) | any ego collision | 8 (0.80%) | 243 (24.37%) |
| CP3 | normal traffic (1,903) | planner-at-fault collision | 25 | 25 |
| CP3 | normal traffic (1,903) | ego collision, off-road, progress | 34, 48, 0.982 | 38, 48, 0.981 |
| CP3 | frozen adversary (900) | planner-at-fault collision | 11 (1.22%) | 19 (2.11%), +0.89 pp [0.11, 1.67] |
| CP3 | retrained adversary (900) | planner-at-fault collision | 35 (3.89%) | 43 (4.78%), +0.89 pp [-0.11, 1.89] |
| CP3 | held-out bank (60) | planner-at-fault collision, frozen | 60 | 56, -6.67 pp [-13.33, -1.67] |
| CP3 | held-out bank (60) | planner-at-fault collision, retrained | 56 (93.3%) | 49 (81.7%), -11.67 pp [-21.67, -3.33] |

## CP3 run 3

CP3 run 3 evaluates the robust planner's selected checkpoint (iteration 4103); normal-traffic tolerance passed. Done criteria were not met: robust does not beat BC in either adversarial mode on the general held-out set. Frozen adversary: 19 vs 11 planner-at-fault collisions (the adversary followed the rules) of 900 (+0.89 pp, CI +0.11 to +1.67; issue #24, significant). Retrained adversary: 43 vs 35 (+0.89 pp, CI -0.11 to +1.89, crossing zero). Only gain: 60 held-out mined crash scenes, small selected set, 56 vs 60 frozen (p=0.125) and 49 vs 56 retrained (p=0.039).

## CPU re-rollout

Note: CPU re-rollout (same 60 held-out bank scenes, same checkpoints) matched BC counts but gave robust 50 planner-at-fault collisions (the adversary followed the rules) vs reported 49 against the retrained adversary (7 saves, 1 loss vs 8 and 1) and 57 vs 56 against the frozen one. Table keeps run 3 numbers.

The counts come from `/workspace/crashhunter-artifacts/cp4/scan-retrained/report.json` (a CPU re-rollout against the retrained adversary): BC 56 planner-at-fault collisions (the adversary followed the rules) versus the robust planner's 50, so discordant pairs b=7 (saves: BC crashed, robust did not) and c=1 (loss: robust crashed, BC did not). Exact two-sided binomial (McNemar) p = 2·P(X≤1 | n=8, 0.5) = 18/256 = 0.0703.
