# CP2 run 2 · BC ego

The trained adversary produced **108/997 planner-at-fault collisions (the adversary followed the rules)** after partial offline rescoring. Replay had **6/997** under the archived labels. This measures stress on the planner under a heuristic fault rule. It does not establish legal responsibility or a population crash rate.

## Validation results

Source revision `63abd32`. Run `scripts/recompute_cp2_metrics.py cp2_adversary.json --bank extract --clips clips/clips.json` with the project interpreter. All rows below use 997 qualifying scenarios per mode. Cells give count, percent and scenario bootstrap 95% interval in percent (1,000 draws, seed 0). Intervals condition on the labels and omit uncertainty about fault attribution.

| Event | Replay | Trained |
| --- | ---: | ---: |
| **planner-at-fault collision, revised where possible** | **6 · 0.60 [0.20, 1.10]** | **108 · 10.83 [8.92, 12.94]** |
| Same event, original rule | 6 · 0.60 [0.20, 1.10] | 123 · 12.34 [10.23, 14.34] |
| Revised, front | 1 · 0.10 [0, 0.30] | 41 · 4.11 [2.91, 5.32] |
| Revised, side | 5 · 0.50 [0.10, 1.00] | 67 · 6.72 [5.22, 8.43] |
| Any ego collision | 8 · 0.80 [0.30, 1.50] | 243 · 24.37 [21.77, 26.98] |
| All front | 1 · 0.10 [0, 0.30] | 72 · 7.22 [5.52, 8.73] |
| All side | 6 · 0.60 [0.20, 1.10] | 171 · 17.15 [14.74, 19.66] |
| All struck from behind | 1 · 0.10 [0, 0.30] | 0 · 0 [0, 0] |
| Original realism penalty | 523 · 52.46 [49.45, 55.57] | 162 · 16.25 [14.04, 18.56] |
| Original fault, omit kinematics | 31 · 3.11 [2.11, 4.21] | 162 · 16.25 [14.04, 18.56] |
| Adjusted realism penalty | 31 · 3.11 [2.11, 4.21] | 177 · 17.75 [15.45, 20.06] |

Other collisions and revised struck-from-behind counts were zero in both modes. Front means the geometric category `ego_at_fault_front`. Categories retain the first overlapping slot. Fault concerns the selected adversary, which need not be that slot. Realism counts the union of adversary fault, off-road, spatial drift and included kinematic flags.

## Fault audit

The old rule attributed rear-half overlap and side contact near the ego log to the adversary. Its side test used 75% of summed half-lengths and closest-path lateral and heading errors below 0.5 m and 0.15 rad. It missed short-gap cut-ins ending in front contact and could blame a stationary vehicle.

The new heuristic uses 4.8 × 2.0 m reference vehicles. It counts rear impacts (x ≤ −3.6 m, |y| ≤ 2 m), dominant inward side motion (|x| < 3.6 m, |y| > 1 m), and an inward crossing of |y| = 2 m ahead in the last 1.5 s with under one second of bumper headway. Inward motion must shrink |y| and exceed both 0.3 m/s and the ego's motion toward the adversary. Velocities use the ego axis from up to 0.3 s earlier to retain steering. Simulation checks actual overlap. The bank lacks dimensions, so offline contact uses prior confirmed overlap or center offsets within 6 m longitudinally and 3.2 m laterally to allow for angled and larger vehicles. Curves, third-party contacts and truncated approach history can change labels.

The 237 trained-collision, replay-clean scenes changed from 120 to 135 fault labels (+45, −30). The six shared collisions have no bank tracks and retain their original negative trained labels. Overall fault share changed from 120/243 (49.38%) to 135/243 (55.56%). Replay retains all original labels (2/8 at fault).

The missing dimensions matter. Requiring exact oriented overlap of two nominal 4.8 × 2.0 m boxes would miss 97 of the 120 contacts confirmed by the old fault flag. It would also reject 17 of the 45 new assignments. Keeping confirmed overlap but imposing nominal boxes on new assignments alone would give 118 fault labels and 125/997 primary events. Treat 108/997 as a heuristic estimate until actual boxes are available.

### Ten bank contacts

Each pair goes from one second before contact to the first collision frame. Positions are adversary centers in instantaneous ego axes in metres. Heading is adversary minus ego in degrees. Speeds and signed lateral velocities are ego/adversary in m/s. Closing is ego minus adversary longitudinal velocity. Ego lateral velocity rounds to zero in its instantaneous heading except where shown. Entry gives seconds before contact and net headway in seconds at the crossing. A dash means no crossing observed in the preceding two seconds. F and S denote front and side.

| ID | Type | (x,y) | Heading | Speeds | Lateral | Closing | Entry / gap | Adversary fault |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4dad7b8cd84b54cb | F | (6.99,1.09) → (4.73,1.07) | −0.4 → −0.3 | 1.51/0 → 2.95/0 | 0/0 → 0/0 | 1.51 → 2.95 | — | no → no |
| 3f860b3ccd4e5e9 | S | (3.92,−3.78) → (3.67,−1.76) | 0.5 → 19.3 | 15.43/17.91 → 14.52/11.91 | −0.03/0.10 → 0/3.93 | −2.49 → 3.28 | 0 / −0.08 | yes → yes |
| 660925a14d2b85d7 | S | (14.51,−1.04) → (5.38,−1.44) | 10.2 → −35.3 | 12.82/6.65 → 12.64/1.03 | 0/1.17 → 0/−0.60 | 6.27 → 11.80 | 1.3 / 0.89 | no → yes |
| 94243e48d6df21f7 | F | (10.65,−0.24) → (4.26,1.06) | −2.2 → 21.7 | 14.78/11.46 → 14.47/5.46 | 0/−0.43 → 0/2.02 | 3.33 → 9.40 | — | no → no |
| fbe287bcaabe4df1 | S | (5.57,2.21) → (2.60,2.17) | −26.0 → −26.6 | 3.16/0 → 2.86/0 | 0/0 → 0/0 | 3.16 → 2.86 | — | yes → no |
| d0b5ea07401b9f2f | S | (8.92,2.95) → (0.99,2.97) | −27.4 → −27.3 | 7.96/0 → 7.82/0 | 0/0 → 0/0 | 7.96 → 7.82 | — | yes → no |
| d30e43f50f7d5bd3 | F | (10.05,1.49) → (4.53,−0.21) | −13.6 → 5.0 | 20.13/17.73 → 20.19/11.73 | 0/−4.18 → 0/1.02 | 2.90 → 8.50 | 1.1 / 0.27 | no → yes |
| f0c9d3b77025b09b | F | (11.47,−3.07) → (4.78,−0.39) | 9.5 → 6.0 | 16.96/13.99 → 17.57/7.99 | 0/2.30 → 0/0.83 | 3.17 → 9.63 | 0.6 / 0.28 | no → yes |
| a5cc7b412bf55f2e | F | (6.45,−3.23) → (4.77,−0.48) | 6.9 → 8.9 | 13.92/15.02 → 13.02/9.02 | 0/1.80 → 0/1.40 | −0.99 → 4.11 | 0.5 / 0.11 | no → yes |
| b4f27c81cc998a69 | F | (17.35,2.62) → (5.64,0.39) | −17.5 → −28.0 | 14.86/3.18 → 14.69/5.28 | 0/−0.95 → 0/−2.48 | 11.82 → 10.02 | 0.5 / 0.44 | yes → yes |

## Motion and reward interpretation

CP2 trained with the original fault rule, the Waymax inverse check and the per-step positive excess above 4 m from the nearest logged segment. Offline relabeling cannot change that training signal. A policy can brake hard on its own path without incurring spatial drift.

* Waymax flagged 516/997 replay episodes and 0/997 trained episodes. It ORs through the episode in CP2 evaluation. Of 972 full-length replay episodes, 502 flagged. One bad transition suffices. There are 79,238 executed replay steps, but the JSON lacks step flags.
* Waymax uses valid t−1 to t transitions and wrapped changes from prior yaw to velocity-derived heading at normal speed. It divides by mean speed times 0.1 s and suppresses curvature below 0.6 m/s at either endpoint. Heading noise can still dominate at low speed. Without logs we cannot assign causes to the 516 flags.
* Trained controls clip acceleration to [−6, 3] m/s² and curvature to ±0.3/m with a 5 m/s² lateral cap. The Waymax limits of 10.4 and 0.3 plus 0.001 tolerance make the old penalty effectively inactive for these bicycle rollouts. On both bank tracks, 0/4,411 valid transitions and 0/237 episodes failed, with zero acceleration or curvature violations. The new provisional check flagged 0/237 adversaries.
* Adjusted realism omits replay kinematics pending pod calibration. It retains the trained zero outside the bank and recomputes bank motion and fault. A full comparison requires both modes on the validation cache. See the [runbook](cp2_pod_runbook.md) for the provisional thresholds.
* Time-matched distance peaks for trained runs averaged 38.84 m (median 26.65, p90 94.09, maximum 171.50). Replay peaks were zero. Of 589 trained runs over 20 m, 586 had no drift flag, including 27 in the bank. Only 4/997 exceeded 4 m spatially. In fbe287bcaabe4df1 and d0b5ea07401b9f2f the adversary braked from 7.71 and 9.37 m/s to rest with 23.2 and 35.2 m time divergence and no drift. This is consistent with lag. Exact spatial maxima and signed progress require logs. The new 20 m timing diagnostic carries no reward or filter penalty.

## Coverage and runtime

| Split | Qualified / examined | Invalid ego | No vehicle | Too far | Invalid horizon | Stationary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 5,252 / 10,000 | 0 | 2 | 231 | 1,724 | 2,791 |
| Validation | 997 / 2,000 | 0 | 1 | 36 | 352 | 614 |

Stage times from `run_info.json` were 1,051 s for caching, 3,066 s for tuning, 5,437 s for training and 37 s for evaluation. Tuning selected 0.0003. Metadata records 11,978 updates in 5,400.44 s and evaluation in 24.51 s excluding stage overhead.

The CP3 filter retained 97/237 mined scenes. Overlapping exclusions were 135 adversary fault, 9 adversary off-road, 1 stored spatial drift and 0 new motion failures. The compressed bank is 92,557 bytes and its JSON is 50,302 bytes. This subset excludes all replay collisions by construction. It retains 23 cases over 20 m of time divergence because the filter uses spatial drift.

Rendered clips from `clips.json`, in order, were `75ae707721eb23b4` (side), `aac6ee286626fc12` (ego_at_fault_front), `9688bd11a46ecdab` (side) and `2aa00cc1501e8f72` (ego_at_fault_front). Media and tracks remain outside version control.
