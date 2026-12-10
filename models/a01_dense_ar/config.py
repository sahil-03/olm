import math
from functools import cache
from typing import Literal

from pydantic import Field

from language.common.config import BaseConfig


class Config(BaseConfig):
    # oscillators: one pool of n_oscillators, densely coupled by one N x N matrix
    n_oscillators: int
    coupling_gain: float  # std of the raw coupling entries at init, before 1/sqrt(N)
    # std of each token's drive (u, v) entries at init: how hard a token pulls the
    # phases, so how much of the previous state each token overwrites
    drive_scale: float = Field(default=math.sqrt(0.5), gt=0.0)

    # dynamics: each token drives the pool for token_time, in steps_per_token steps
    steps_per_token: int
    token_time: float

    # readout: 0 = linear head on (sin, cos); > 0 = MLP with this hidden width
    readout_hidden: int = Field(default=0, ge=0)

    # truncated rollout
    burn_in: int  # leading positions excluded from the loss (phases still warming up)
    gradient_horizon: int  # gradients stop every this many tokens
    checkpoint_rollout: bool = False  # recompute each token's steps in backward

    # dynamics (K, omega, drive) vs readout optimization
    # True: each group's gradient is clipped to grad_clip on its own, so the large
    # gradient through the chaotic rollout can't shrink the readout's update too
    separate_clip: bool = False
    dynamics_lr_scale: float = Field(default=1.0, gt=0.0)  # dynamics lr / lr

    # ablation: True trains only the readout (a reservoir computer)
    freeze_dynamics: bool = False


Preset = Literal["dev", "base"]


@cache
def load_config(preset: Preset) -> Config:
    if preset == "dev":
        # The 2026-11-09 run (3.40 bits/char on char-level Tiny Shakespeare).
        return Config(
            n_oscillators=256,
            coupling_gain=0.1,
            steps_per_token=2,
            token_time=1.0,
            burn_in=16,
            gradient_horizon=64,
            batch_size=64,
            seq_len=64,
            lr=1e-3,
            decay_per_step=1e-5,
            grad_clip=1.0,
            warmup_ratio=0.1,
            max_steps=3_000,
            eval_every=250,
            eval_batches=20,
        )
    if preset == "base":
        # Model fields for TinyStories phase 1; run.py adds TINYSTORIES_PHASE1.
        return Config(
            n_oscillators=512,
            coupling_gain=0.1,
            steps_per_token=4,
            token_time=1.0,
            burn_in=16,
            gradient_horizon=64,
            batch_size=256,
            seq_len=64,
            lr=1e-3,
            decay_per_step=1e-5,
            grad_clip=1.0,
            warmup_ratio=0.1,
            max_steps=6_000,
            eval_every=500,
            eval_batches=20,
        )
    raise ValueError(f"Unknown preset: {preset!r}")
