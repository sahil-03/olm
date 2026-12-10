"""Shared Modal scaffold for every architecture's run.py.

An architecture is a package models/<name>/ with
  config.py  load_config(preset: str) -> a BaseConfig subclass
  train.py   train(config, args: argparse.Namespace) -> None
  run.py     its Modal entrypoints, built on Job and spawn_group below

A run.py looks like:

    from language.experiments import H100, Job, app, spawn_group

    ARCH = __package__  # "models.<name>"

    @app.local_entrypoint()
    def lr_sweep() -> None:
        spawn_group({f"lr{lr}": Job(ARCH, H100, {"lr": lr}) for lr in (1e-3, 3e-3)},
                    group="<name>-lr-sweep")

and launches with: uv run modal run -d -m models.<name>.run::lr_sweep
"""

import importlib
import time
from argparse import Namespace
from dataclasses import dataclass, field
from typing import Any

import modal

from language.modal_app import VOLUME_DIR, WANDB_PROJECT, app, image, volume

__all__ = ["A10G", "H100", "TINYSTORIES_PHASE1", "Job", "app", "spawn_group"]

A10G = "A10G"
H100 = "H100!"


@app.function(
    image=image,
    gpu=H100,  # default; Job.gpu overrides it per run
    memory=16 * 1024,  # prepared token files are held in CPU memory
    volumes={str(VOLUME_DIR): volume},
    secrets=[modal.Secret.from_name("oscillator-lm-wandb")],
    timeout=12 * 60 * 60,
    retries=2,  # each retry can resume from the run's latest checkpoint
)
def run_training(
    arch: str,
    run_name: str,
    preset: str,
    overrides: dict[str, Any],
    wandb_group: str,
    seed: int = 0,
) -> None:
    from language.common.config import with_overrides

    load_config = importlib.import_module(f"{arch}.config").load_config
    train = importlib.import_module(f"{arch}.train").train
    config = with_overrides(load_config(preset), overrides)
    args = Namespace(
        arch=arch,
        preset=preset,
        run_name=run_name,
        device="cuda",
        data_dir=VOLUME_DIR / "data",
        runs_dir=VOLUME_DIR / "runs",
        seed=seed,
        wandb_project=WANDB_PROJECT,
        wandb_group=wandb_group,
    )
    train(config, args)
    volume.commit()


@dataclass(frozen=True)
class Job:
    """One run in a group: its architecture package, GPU, overrides, seed, preset."""

    arch: str
    gpu: str
    overrides: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    preset: str = "dev"


def spawn_group(jobs: dict[str, Job], group: str) -> None:
    """Every job runs in parallel in its own container, on its own GPU type."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    calls = [
        run_training.with_options(gpu=job.gpu).spawn(
            arch=job.arch,
            run_name=f"{group}-{name}-{stamp}",
            preset=job.preset,
            overrides=job.overrides,
            wandb_group=group,
            seed=job.seed,
        )
        for name, job in jobs.items()
    ]
    modal.FunctionCall.gather(*calls)


# Phase-1 setup, shared by every TinyStories experiment so they can't drift apart:
# 100M tokens per run on TinyStories BPE-1024.
_BATCH, _SEQ_LEN = 256, 64
TINYSTORIES_PHASE1 = {
    "dataset": "tinystories",
    "tokenizer": "bpe",
    "bpe_vocab_size": 1024,
    "batch_size": _BATCH,
    "seq_len": _SEQ_LEN,
    "max_steps": 100_000_000 // (_BATCH * _SEQ_LEN),
    "eval_every": 500,
}


# One-time data setup: uv run modal run -m language.experiments::prepare_data
@app.function(
    image=image,
    cpu=8,
    memory=48 * 1024,
    volumes={str(VOLUME_DIR): volume},
    timeout=6 * 60 * 60,
)
def prepare_tinystories(vocab_sizes: list[int]) -> list[dict]:
    from language.common.data import prepared_name
    from language.common.prepare import prepare

    data_dir = VOLUME_DIR / "data"
    summaries = []
    for vocab_size in vocab_sizes:  # one container: the raw files download once
        out_dir = data_dir / prepared_name("tinystories", vocab_size)
        summaries.append(prepare(out_dir, vocab_size, data_dir / "tinystories-raw"))
        volume.commit()
    return summaries


@app.local_entrypoint()
def prepare_data(vocab_sizes: str = "1024,4096") -> None:
    sizes = [int(size) for size in vocab_sizes.split(",")]
    for summary in prepare_tinystories.remote(sizes):
        print(summary)
