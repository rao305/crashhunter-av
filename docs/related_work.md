# Related work

CrashHunter builds on work that generates safety-critical driving scenarios and then uses them to harden a planner. Three papers are the closest comparisons.

**AdvSim** — Wang et al., "AdvSim: Generating Safety-Critical Scenarios for Self-Driving Vehicles", CVPR 2021, [arXiv:2101.06549](https://arxiv.org/abs/2101.06549). AdvSim perturbs actors' trajectories in a physically plausible way and updates the LiDAR to match, so it attacks the full LiDAR-based autonomy stack, not just planning. The authors show robustness improves by retraining on AdvSim scenarios.

**KING** — Hanselmann et al., "KING: Generating Safety-Critical Driving Scenarios for Robust Imitation via Kinematics Gradients", ECCV 2022, [arXiv:2204.13683](https://arxiv.org/abs/2204.13683). In CARLA, KING optimizes background-traffic trajectories with gradients through a kinematic bicycle proxy model and reports a 20% higher success rate than black-box optimization. It solves generated scenarios with a privileged rule-based expert to get imitation data; fine-tuning reduces collisions on held-out KING and hand-crafted scenarios.

**STRIVE** — Rempe et al., "Generating Useful Accident-Prone Driving Scenarios via a Learned Traffic Model", CVPR 2022, [arXiv:2112.05077](https://arxiv.org/abs/2112.05077). STRIVE optimizes in the latent space of a graph-based conditional VAE traffic model trained on nuScenes, so scenarios stay plausible, then finds a solution for each scenario so it remains solvable, and closes the loop by tuning a rule-based planner's hyperparameters.

CrashHunter differs. Its PPO adversary controls one selected nearby vehicle in Waymax, on real WOMD scenarios, under penalties for adversary fault, adversary off-road, drift from the log, and kinematic infeasibility; the ego is a BC waypoint planner. CP3 fine-tunes the BC planner with PPO and a KL penalty toward frozen BC, mixing logged traffic, live adversary attacks, and replayed mined crash scenes, then retrains the adversary against the resulting robust planner.

The main contrast: the three papers optimize per scenario with gradients or latent-space search, while CrashHunter learns a closed-loop RL adversary policy. KING and STRIVE target imitation or rule-based planners in CARLA or nuScenes-based simulation; AdvSim works from LiDAR. All three show their method helping on held-out splits.

| | AdvSim | KING | STRIVE | CrashHunter |
| --- | --- | --- | --- | --- |
| Scenario generation | trajectory perturbation + LiDAR | kinematics gradients in CARLA | latent VAE optimization | learned RL policy |
| Simulation | LiDAR stack | CARLA | nuScenes-based | Waymax (WOMD) |
| Target planner | full stack | imitation | rule-based | BC waypoint |

The results are mixed. The adversary finds many crashes for BC: 108/997 planner-at-fault collisions (the adversary followed the rules) versus 6 for log replay. The robust planner reduces planner-at-fault collisions (the adversary followed the rules) on held-out mined crash scenes but regresses on general held-out validation against the frozen adversary. Numbers are in the README results table.
