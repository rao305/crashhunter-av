"""Immutable settings for future training and evaluation checkpoints."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class DataConfig:
    """Validation samples come exclusively from the held-out split."""

    num_train_scenarios: int = 10_000
    num_val_scenarios: int = 2_000
    train_split: str = "training"
    val_split: str = "validation"
    val_seed: int = 42
    max_num_objects: int = 128
    horizon: int = 80
    frequency_hz: int = 10
    data_path: str | None = None
    root: str = "gs://waymo_open_dataset_motion_v_1_3_0"
    training_path: str | None = None
    validation_path: str | None = None
    train_seed: int = 17
    train_per_shard: int = 487
    val_per_shard: int = 293
    shard_margin: int = 1


@dataclass(frozen=True)
class TuningConfig:
    rounds: int = 1
    search_space: str = "Try learning rates 0.0001 and 0.0003 for training, selection radii 20 and 30 m for evaluation."


@dataclass(frozen=True)
class _Checkpoint:
    data: DataConfig = DataConfig()
    tuning: TuningConfig = TuningConfig()

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class IDMConfig:
    desired_vel: float = 30.0
    lookahead_m: int = 50
    headway_m: int = 30
    time_headway: float = 2.0
    min_spacing: float = 2.0
    max_accel: float = 2.0
    comfortable_decel: float = 4.0


@dataclass(frozen=True)
class CP1PlannerConfig(_Checkpoint):
    idm: IDMConfig = IDMConfig()
    learning_rates: tuple[float, ...] = (1e-4, 3e-4)
    baseline: str = "idm"
    bc_epochs: int = 40
    dart_fraction: float = 0.5
    sigma_lat: float = 0.5
    sigma_yaw: float = 0.05
    speed_noise: float = 0.1
    batch_size: int = 4096
    seed: int = 0
    scene_batch: int = 8
    hidden_sizes: tuple[int, ...] = (512, 512, 512)


@dataclass(frozen=True)
class CP2AdversaryConfig(_Checkpoint):
    horizon: int | None = None
    jitter: float = 0.3
    drift_threshold_m: float = 4.0
    # Provisional 10 Hz motion limits pending validation log calibration.
    min_speed_mps: float = 2.0
    max_accel_mps2: float = 8.0
    max_jerk_mps3: float = 20.0
    max_lateral_mps2: float = 8.0
    max_curvature_inv_m: float = 0.3
    persistence_steps: int = 3
    num_envs: int = 64
    decision_interval: int = 5
    front_progress_reward: float = 2.0
    rollout_length: int = 80
    epochs: int = 4
    minibatches: int = 8
    lr: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    total_steps: int = 5_120_000
    selection_radius_m: float = 30
    ego_collision_reward: float = 10
    ego_offroad_reward: float = 3
    adversary_at_fault_penalty: float = 5
    kinematic_infeasibility_penalty: float = 2
    adversary_offroad_penalty: float = 3
    log_drift_penalty: float = 0.1
    idm: IDMConfig = IDMConfig()


@dataclass(frozen=True)
class CP3EvalConfig(_Checkpoint):
    num_scenarios: int = 1_000
    adversary_modes: tuple[Literal["replay", "frozen", "retrained"], ...] = (
        "replay",
        "frozen",
        "retrained",
    )
    bootstrap_samples: int = 1000
    ci: float = 0.95


def get_config(cp: int | str):
    configs = {"1": CP1PlannerConfig, "2": CP2AdversaryConfig, "3": CP3Config}
    key = str(cp).lower().removeprefix("cp")
    if key not in configs:
        raise ValueError("Expected CP1, CP2 or CP3")
    return configs[key]()


def to_dict(config):
    return asdict(config)


def fixture_sanity_config():
    """Small local PPO exercise."""
    return CP2AdversaryConfig(
        # A deliberately late-reacting fixture ego lets a passing car
        # establish a lead and then brake before the five-second horizon.
        idm=IDMConfig(
            desired_vel=15.0,
            max_accel=4.0,
            lookahead_m=1,
            headway_m=0,
            time_headway=0.0,
            min_spacing=0.0,
            comfortable_decel=20.0,
        ),
        num_envs=64,
        rollout_length=50,
        horizon=50,
        total_steps=64 * 50 * 120,
        epochs=4,
        minibatches=2,
        lr=0.005,
        jitter=0.15,
        entropy_coef=0.003,
    )


def cp2_real_config():
    return CP2AdversaryConfig(
        num_envs=256,
        horizon=80,
        rollout_length=80,
        jitter=0,
        tuning=TuningConfig(search_space="Learning rates 0.0003 and 0.0001"),
    )


@dataclass(frozen=True)
class Tolerance:
    ego_collision: float = 0.01
    ego_offroad: float = 0.01
    progress: float = 0.02


@dataclass(frozen=True)
class CP3Config(_Checkpoint):
    tolerance: Tolerance = Tolerance()
    train_seconds: int = 5400
    select_every: float = 0.0
    adv_retrain_seconds: int = 2400
    seed: int = 0
    bootstrap_samples: int = 1000
    ci_level: float = 0.95
    bootstrap_seed: int = 0
    num_envs: int = 128
    adv_fraction: float = 0.5
    bank_fraction: float = 0.25
    bank_live: bool = False
    increment_actions: bool = True
    sigma0: float = 0.02
    kl_coef: float = 1 / 4500
    lr: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 3
    minibatches: int = 8
    progress_weight: float = 1.0
    collision_cost: float = 3.0
    offroad_cost: float = 2.0
    min_speed_mps: float = 0.0
    jerk_limit: float = 10.0
    lateral_limit: float = 3.0
    jerk_cost: float = 0.0001
    lateral_cost: float = 0.001
    deviation_limit: float = 2.0
    deviation_cost: float = 0.005
