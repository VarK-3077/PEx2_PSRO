"""Configuration management for PEx2PSRO.

All game-varying hyperparameters are configurable via YAML files.
Dataclass defaults match the paper's naive_mdp proof-of-concept.
"""

import yaml
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class GameConfig:
    name: str = "naive_mdp"
    params: dict = field(default_factory=dict)  # game-specific, fully replaced from YAML
    n_players: int = 2
    symmetric: bool = True
    obs_type: str = "observation"  # "observation" or "information_state"


@dataclass
class SACConfig:
    hidden_sizes: list = field(default_factory=lambda: [50, 50])
    actor_lr: float = 3e-5
    critic_lr: float = 3e-4
    lr: float = 3e-4  # alpha optimizer lr
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.01  # SAC entropy coefficient
    batch_size: int = 64
    buffer_size: int = 100000
    total_steps: int = 100000
    warmup_steps: int = 1000
    update_every: int = 1  # gradient update every N env steps
    num_envs: int = 64     # parallel envs for vectorized training
    num_eval_trajs: int = 1000  # eval episodes for welfare buffer
    num_critics: int = 2
    target_entropy_ratio: float = 0.98
    log_interval: int = 10000
    opponent_epsilon: float = 0.2  # Opponent random action probability during SAC training
    gro_alpha: float = 1.0         # GRO weight: 1.0 = individual payoff only, <1.0 = blend with others'


@dataclass
class ConsensusConfig:
    enabled: bool = True
    bc_lr: float = 3e-4
    bc_epochs: int = 1
    bc_batch_size: int = 128
    bc_min_entropy: float = 0.8
    hidden_size: int = 50
    n_hidden: int = 2
    policy_constraint: float = 0.1  # β_init
    policy_constraint_steps: int = 20  # S_β
    exploration_type: str = "Ex2PSRO"
    clear_trajectories: bool = False
    perturb_all: bool = False


@dataclass
class PSROConfig:
    iterations: int = 100
    sims_per_entry: int = 200
    training_steps: int = 1000000  # env steps per RL policy
    meta_strategy: str = "prd_collab"
    number_policies_selected: int = 1
    prd_iterations: int = 50000
    prd_gamma: float = 0.0
    br_frequency: int = -1  # -1 = first BR then SAC+KL, 0 = first BR then pure BC, 1 = all BR, N = every Nth BR


@dataclass
class RRDConfig:
    lambda_init: float = 5.0
    lambda_final: float = 0.0
    explore_init: float = 0.0
    explore_final: float = 0.0
    anneal_steps: int = 25


@dataclass
class BufferConfig:
    welfare_top_n: int = 1000          # Top-N trajectories for BC training
    max_buffer_size: int = 100000      # Hard cap on stored trajectories
    bc_top_n: int = 0                  # If >0, BC uses this many (overrides welfare_top_n)
    criterion: str = "ex2psro"         # "ex2psro" = min(returns), "max_welfare" = sum
    normalize_method: str = "none"     # "none", "percentile", or "zscore"
    welfare_weighted_bc: bool = False  # Weight BC transitions by trajectory welfare score
    # bc_mode: "shared" = per-player BC from shared buffer (default)
    #          "separate_buffer" = per-player BC from separate buffers (author baseline)
    #          "role_conditioned" = single BC for all players, conditioned on role one-hot
    bc_mode: str = "shared"
    seed_rollouts: int = 5000      # Number of random rollouts for buffer seeding
    welfare_thresholds: list = field(default_factory=list)  # Print count of buffer entries >= each value


@dataclass
class PEx2Config:
    game: GameConfig = field(default_factory=GameConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    psro: PSROConfig = field(default_factory=PSROConfig)
    rrd: RRDConfig = field(default_factory=RRDConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    seed: int = 1
    save_path: str = "./results"


def _merge_dict(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _merge_dict(base[k], v)
        else:
            base[k] = v
    return base


def load_config(yaml_path: Optional[str] = None) -> PEx2Config:
    """Load config from YAML, falling back to defaults for missing fields."""
    defaults = asdict(PEx2Config())

    if yaml_path is not None:
        with open(yaml_path) as f:
            overrides = yaml.safe_load(f) or {}
        _merge_dict(defaults, overrides)

    return PEx2Config(
        game=GameConfig(**defaults["game"]),
        sac=SACConfig(**defaults["sac"]),
        consensus=ConsensusConfig(**defaults["consensus"]),
        psro=PSROConfig(**defaults["psro"]),
        rrd=RRDConfig(**defaults["rrd"]),
        buffer=BufferConfig(**defaults["buffer"]),
        seed=defaults["seed"],
        save_path=defaults["save_path"],
    )
