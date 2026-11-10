"""Training utilities shared by every model family. Each family keeps its own loop."""

import json
import math
from pathlib import Path
from typing import Any

import torch
import wandb
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR

from language.common.config import BaseConfig


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def skips_decay(name: str) -> bool:
    # omega and every bias (including all readout-MLP biases) are not decayed.
    return name == "omega" or name.endswith("bias")


def build_optimizer(model: nn.Module, config: BaseConfig) -> torch.optim.Optimizer:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    # AdamW shrinks weights by lr * weight_decay per step, so dividing by the peak lr
    # makes decay_per_step the actual per-step shrink at peak lr.
    weight_decay = config.decay_per_step / config.lr
    groups = [
        {
            "params": [p for n, p in named if not skips_decay(n)],
            "weight_decay": weight_decay,
        },
        {"params": [p for n, p in named if skips_decay(n)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.lr, betas=(0.9, 0.95))


def build_scheduler(optimizer: torch.optim.Optimizer, config: BaseConfig) -> LambdaLR:
    warmup_steps = max(1, int(config.warmup_ratio * config.max_steps))

    def scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, config.max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, scale)


def bigram_nats(train: Tensor, val: Tensor, vocab_size: int) -> float:
    train, val = train.cpu(), val.cpu()
    pairs = torch.bincount(train[:-1] * vocab_size + train[1:], minlength=vocab_size**2)
    counts = pairs.reshape(vocab_size, vocab_size).float() + 0.1
    log_probs = (counts / counts.sum(dim=1, keepdim=True)).log()
    return -log_probs[val[:-1], val[1:]].mean().item()


def get_rng_state(device: torch.device) -> dict[str, Tensor]:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    return state


def set_rng_state(state: dict[str, Tensor], device: torch.device) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["device"].cpu(), device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["device"].cpu())


def save_atomic(payload: dict[str, Any], path: Path) -> None:
    # An interrupted save must never replace a good checkpoint with a partial file.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def truncate_metrics(path: Path, last_step: int) -> None:
    # Metrics are written just before a checkpoint, so a crash between the two can
    # leave a record the resumed run will write again.
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["step"] <= last_step]
    path.write_text("".join(line + "\n" for line in kept))


def append_metrics(path: Path, record: dict[str, Any]) -> None:
    # Open and close per record: Modal volume commits may skip files still open for
    # writing, so a file held open all run could be lost if the job were interrupted.
    with open(path, "a") as log:
        log.write(json.dumps(record) + "\n")


def start_wandb(
    config: BaseConfig,
    run_dir: Path,
    project: str | None,
    group: str | None,
    extra: dict[str, Any],
) -> wandb.Run | None:
    if project is None:
        return None
    return wandb.init(
        project=project,
        group=group,
        name=run_dir.name,
        id=run_dir.name,  # a resumed job continues the same W&B run
        resume="allow",
        dir=run_dir,
        config={**config.model_dump(), **extra},
    )
