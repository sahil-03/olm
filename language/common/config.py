import argparse
from typing import Any, Literal, Self, get_args, get_origin

from pydantic import BaseModel, Field, model_validator


class BaseConfig(BaseModel):
    # data: "tinyshakespeare" is fit from the raw text at load time (tokenizer "char"
    # or "bpe"); "tinystories" is read from a prepared BPE directory (see prepare.py)
    dataset: Literal["tinyshakespeare", "tinystories"] = "tinyshakespeare"
    tokenizer: Literal["char", "bpe"] = "char"
    bpe_vocab_size: int = 512
    batch_size: int
    seq_len: int

    # optimization
    lr: float
    decay_per_step: float
    grad_clip: float
    warmup_ratio: float
    max_steps: int
    # 0 = train to max_steps; > 0 = end at this step, with max_steps' lr schedule
    # unchanged (a cheap look at the start of a long run)
    stop_after: int = Field(default=0, ge=0)
    eval_every: int
    eval_batches: int

    @model_validator(mode="after")
    def _tinystories_is_bpe(self) -> Self:
        if self.dataset == "tinystories" and self.tokenizer != "bpe":
            raise ValueError("tinystories is prepared with BPE: set tokenizer='bpe'")
        return self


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
