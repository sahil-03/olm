from functools import lru_cache
from typing import Literal

from language.common.config import BaseConfig


class Config(BaseConfig):
    # dynamics: each token is integrated for token_time in steps_per_token steps
    steps_per_token: int
    token_time: float

    # truncated rollout
    burn_in: int  # leading positions excluded from the loss
    gradient_horizon: int  # gradients stop every this many tokens
    checkpoint_rollout: bool


@lru_cache(maxsize=1)
def load_config(config_type: Literal["dev", "baseline", "full"]) -> Config:
    if config_type == "dev":
        return Config(
            n_oscillators=256,
            steps_per_token=2,
            token_time=1.0,
            coupling_gain=0.1,
            batch_size=64,
            seq_len=64,
            burn_in=16,
            gradient_horizon=64,
            lr=1e-3,
            decay_per_step=1e-5,
            grad_clip=1.0,
            warmup_ratio=0.1,
            max_steps=3_000,
            eval_every=250,
            eval_batches=20,
            freeze_dynamics=False,
            checkpoint_rollout=False,
        )
    if config_type == "baseline":
        return Config(
            n_oscillators=512,
            steps_per_token=5,
            token_time=1.0,
            coupling_gain=0.1,
            batch_size=128,
            seq_len=128,
            burn_in=16,
            gradient_horizon=64,
            lr=1e-3,
            decay_per_step=1e-5,
            grad_clip=1.0,
            warmup_ratio=0.1,
            max_steps=10_000,
            eval_every=250,
            eval_batches=20,
            freeze_dynamics=False,
            checkpoint_rollout=False,
        )
    if config_type == "full":
        return Config(
            n_oscillators=1024,
            steps_per_token=10,
            token_time=1.0,
            coupling_gain=0.1,
            batch_size=256,
            seq_len=256,
            burn_in=16,
            gradient_horizon=64,
            lr=1e-3,
            decay_per_step=1e-5,
            grad_clip=1.0,
            warmup_ratio=0.1,
            max_steps=30_000,
            eval_every=250,
            eval_batches=20,
            freeze_dynamics=False,
            checkpoint_rollout=True,
        )
    raise ValueError(f"Unknown config type: {config_type!r}")
