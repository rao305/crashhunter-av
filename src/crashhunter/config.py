"""Immutable settings for future training and evaluation checkpoints."""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class DataConfig:
    """Validation samples come exclusively from the held-out split."""

    num_train_scenarios: int = 10_000
    num_val_scenarios: int = 1_000
    train_split: str = "training"
    val_split: str = "validation"
    val_seed: int = 42
    max_num_objects: int = 32
    horizon: int = 80
    frequency_hz: int = 10
    data_path: str | None = None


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
class CP1PlannerConfig(_Checkpoint):
    baseline: str = "idm"
    bc_epochs: int = 10
    batch_size: int = 128
    lr: float = 0.0003
    hidden_sizes: tuple[int, ...] = (128, 128)


@dataclass(frozen=True)
class CP2AdversaryConfig(_Checkpoint):
    num_envs: int = 64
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
    configs = {"1": CP1PlannerConfig, "2": CP2AdversaryConfig, "3": CP3EvalConfig}
    key = str(cp).lower().removeprefix("cp")
    if key not in configs:
        raise ValueError("Expected CP1, CP2 or CP3")
    return configs[key]()


def to_dict(config):
    return asdict(config)
