"""Config fields shared by every model family, and helpers that work on any of them.

Each family (autoregressive, diffusion, ...) subclasses BaseConfig with its own
fields and presets in its own config.py.
"""

import argparse
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel


class BaseConfig(BaseModel):
    # oscillators
    n_oscillators: int
    coupling_gain: float

    # readout (see ReadoutTransform in oscillators.py); defaults = the original
    # linear readout on absolute phases, so older checkpoints load unchanged
    readout_relativization: Literal["absolute", "mean_relative", "ref_oscillator"] = (
        "absolute"
    )
    readout_hidden: int = 0  # 0 = linear head; > 0 = MLP with this hidden width

    # data
    batch_size: int
    seq_len: int

    # optimization
    lr: float
    decay_per_step: float
    grad_clip: float
    warmup_ratio: float
    max_steps: int
    eval_every: int
    eval_batches: int

    # experiment
    freeze_dynamics: bool


def with_overrides[C: BaseConfig](config: C, overrides: dict[str, Any]) -> C:
    # Unlike model_copy(update=...), this re-runs validation on the result.
    return type(config).model_validate({**config.model_dump(), **overrides})


def add_config_flags(parser: argparse.ArgumentParser, cls: type[BaseConfig]) -> None:
    """One optional --flag per config field; unset flags keep the preset's value."""
    for name, field in cls.model_fields.items():
        flag = "--" + name.replace("_", "-")
        if field.annotation is bool:
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=None
            )
        elif get_origin(field.annotation) is Literal:
            parser.add_argument(flag, choices=get_args(field.annotation), default=None)
        else:
            parser.add_argument(flag, type=field.annotation, default=None)


def config_overrides(args: argparse.Namespace, cls: type[BaseConfig]) -> dict[str, Any]:
    return {
        name: getattr(args, name)
        for name in cls.model_fields
        if getattr(args, name) is not None
    }
