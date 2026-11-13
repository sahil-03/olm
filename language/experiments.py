"""Modal functions and entrypoints for training runs. Launch one with:

uv run modal run -d -m language.experiments::run_preset --model <package>

A model is a package under language/ (language/<package>/__init__.py) that exports
  load_config(preset: str) -> BaseConfig subclass
  train(config, args: argparse.Namespace) -> None
"""

import importlib
import time
from argparse import Namespace
from dataclasses import dataclass, field
from typing import Any

import modal

from language.modal_app import VOLUME_DIR, WANDB_PROJECT, app, image, volume

__all__ = ["app"]  # `modal run -m language.experiments` looks up `app`

A10G = "A10G"
H100 = "H100!"


def model_package(model: str) -> Any:
    return importlib.import_module(f"language.{model}")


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
    model: str,
    run_name: str,
    preset: str,
    overrides: dict[str, Any],
    wandb_group: str,
    seed: int = 0,
) -> None:
    from language.common.config import with_overrides

    package = model_package(model)
    config = with_overrides(package.load_config(preset), overrides)
    args = Namespace(
        model=model,
        preset=preset,
        run_name=run_name,
        device="cuda",
        data_dir=VOLUME_DIR / "data",
        runs_dir=VOLUME_DIR / "runs",
        seed=seed,
        wandb_project=WANDB_PROJECT,
        wandb_group=wandb_group,
    )
    package.train(config, args)
    volume.commit()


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


@dataclass(frozen=True)
class Job:
    """One run in a group: its model package, GPU, config overrides, seed, preset."""

    model: str
    gpu: str
    overrides: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    preset: str = "dev"


def new_run_name(label: str) -> str:
    return f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"


def spawn_group(jobs: dict[str, Job], group: str) -> None:
    # Every job runs in parallel in its own container, on its own GPU type.
    calls = [
        run_training.with_options(gpu=job.gpu).spawn(
            model=job.model,
            run_name=new_run_name(f"{group}-{job_name}"),
            preset=job.preset,
            overrides=job.overrides,
            wandb_group=group,
            seed=job.seed,
        )
        for job_name, job in jobs.items()
    ]
    modal.FunctionCall.gather(*calls)


def token_budget_steps(tokens: int, batch_size: int, seq_len: int) -> int:
    return tokens // (batch_size * seq_len)


# Phase-1 setup, shared by every TinyStories experiment so they can't drift apart:
# 100M tokens per run on TinyStories BPE-1024.
PHASE1_BATCH, PHASE1_SEQ_LEN = 256, 64
TINYSTORIES_PHASE1 = {
    "dataset": "tinystories",
    "tokenizer": "bpe",
    "bpe_vocab_size": 1024,
    "batch_size": PHASE1_BATCH,
    "seq_len": PHASE1_SEQ_LEN,
    "max_steps": token_budget_steps(100_000_000, PHASE1_BATCH, PHASE1_SEQ_LEN),
    "eval_every": 500,
}


@app.local_entrypoint()
def run_preset(model: str, preset: str = "dev", seed: int = 0) -> None:
    run_training.remote(
        model=model,
        run_name=new_run_name(f"{model}-{preset}-seed{seed}"),
        preset=preset,
        overrides={},
        wandb_group=f"{model}-{preset}",
        seed=seed,
    )


@app.local_entrypoint()
def prepare_data(vocab_sizes: str = "1024,4096") -> None:
    sizes = [int(size) for size in vocab_sizes.split(",")]
    for summary in prepare_tinystories.remote(sizes):
        print(summary)


def read_volume_file(path: str) -> str:
    try:
        return b"".join(volume.read_file(path)).decode()
    except Exception as error:  # Modal raises its own not-found error type
        if "not found" in str(error).lower() or "no such" in str(error).lower():
            raise FileNotFoundError(path) from error
        raise


def fit_best_lr(points: dict[float, float]) -> str:
    """Parabola through the best lr and its two neighbours, in log10(lr)."""
    import numpy as np

    if not points:
        return "no finished runs"
    if len(points) == 1:
        return "need at least 3 learning rates to fit"
    lrs = sorted(points)
    i = min(range(len(lrs)), key=lambda k: points[lrs[k]])
    if i == 0:
        return f"best lr {lrs[i]:g} is the lowest tried: extend the grid lower"
    if i == len(lrs) - 1:
        return f"best lr {lrs[i]:g} is the highest tried: extend the grid higher"
    x = np.log10(lrs[i - 1 : i + 2])
    y = [points[lr] for lr in lrs[i - 1 : i + 2]]
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        return f"no clear minimum around lr {lrs[i]:g}: the curve is flat or noisy"
    x_best = -b / (2 * a)
    return (
        f"fitted best lr ~ {10**x_best:.2g} (between {lrs[i - 1]:g} and "
        f"{lrs[i + 1]:g}; predicted {np.polyval([a, b, c], x_best):.4f} bits/char). "
        "Differences under ~0.005 bits/char are within seed noise."
    )
