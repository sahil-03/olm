from functools import cache
from typing import Literal

from language.common.config import BaseConfig


class Config(BaseConfig):
    # model: token embedding -> one GRU layer -> linear readout
    embed_size: int
    hidden_size: int  # the recurrent state; match a01's n_oscillators to compare

    # loss: leading positions excluded, as in a01, so both score the same positions
    burn_in: int


Preset = Literal["dev"]


@cache
def load_config(preset: Preset) -> Config:
    if preset == "dev":
        # a01's dev recipe (data, batch, lr schedule, steps, eval) with a GRU.
        return Config(
            embed_size=64,
            hidden_size=256,
            burn_in=16,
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
    raise ValueError(f"Unknown preset: {preset!r}")
