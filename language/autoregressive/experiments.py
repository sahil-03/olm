"""Autoregressive Modal functions and experiment entrypoints. Launch one with:

uv run modal run -d -m language.autoregressive.experiments::horizon_sweep
"""

import time
from argparse import Namespace
from typing import Any

import modal

from language.modal_app import VOLUME_DIR, WANDB_PROJECT, app, image, volume

__all__ = ["app"]  # `modal run -m language.autoregressive.experiments` looks up `app`

SHORT_CONTEXT = {"seq_len": 64, "batch_size": 512}
LONG_CONTEXT = {"seq_len": 256, "batch_size": 128}  # same tokens per step as short


@app.function(
    image=image,
    gpu="H100!",
    volumes={str(VOLUME_DIR): volume},
    secrets=[modal.Secret.from_name("oscillator-lm-wandb")],
    timeout=12 * 60 * 60,
    retries=2,  # each retry resumes from the run's latest checkpoint
)
def run_training(
    run_name: str,
    preset: str,
    overrides: dict[str, Any],
    wandb_group: str,
    seed: int = 0,
) -> None:
    from language.autoregressive.config import load_config
    from language.autoregressive.train import train
    from language.common.config import with_overrides

    config = with_overrides(load_config(preset), overrides)
    args = Namespace(
        preset=preset,
        run_name=run_name,
        device="cuda",
        data=VOLUME_DIR / "data" / "tinyshakespeare.txt",
        runs_dir=VOLUME_DIR / "runs",
        seed=seed,
        overfit_one_batch=False,
        wandb_project=WANDB_PROJECT,
        wandb_group=wandb_group,
    )
    train(config, args)
    volume.commit()


def new_run_name(label: str) -> str:
    return f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"


def spawn_group(
    jobs: dict[str, dict[str, Any]],
    group: str,
    name_prefix: str | None = None,
    preset: str = "baseline",
) -> None:
    prefix = name_prefix or group
    calls = [
        run_training.spawn(
            run_name=new_run_name(f"{prefix}-{job_name}"),
            preset=preset,
            overrides=job_overrides,
            wandb_group=group,
        )
        for job_name, job_overrides in jobs.items()
    ]
    modal.FunctionCall.gather(*calls)


@app.local_entrypoint()
def smoke_test() -> None:
    run_training.remote(
        run_name=new_run_name("baseline-smoke"),
        preset="baseline",
        overrides={"max_steps": 200, "eval_every": 50, "eval_batches": 5},
        wandb_group="smoke",
    )


@app.local_entrypoint()
def run_preset(
    preset: str = "dev", frozen: bool = False, seed: int = 0, run_name: str = ""
) -> None:
    kind = "frozen" if frozen else "trained"
    run_training.remote(
        run_name=run_name or new_run_name(f"{preset}-{kind}-seed{seed}"),
        preset=preset,
        overrides={"freeze_dynamics": True} if frozen else {},
        wandb_group=preset,
        seed=seed,
    )


@app.local_entrypoint()
def baseline_comparison() -> None:
    long_context = {**LONG_CONTEXT, "gradient_horizon": 64}
    spawn_group(
        {
            "control": {**SHORT_CONTEXT, "gradient_horizon": 64},
            "long-context": long_context,
            "short-horizon": {**long_context, "gradient_horizon": 32},
            "frozen": {**long_context, "freeze_dynamics": True},
        },
        group="baseline-comparison",
        name_prefix="baseline",
    )


@app.local_entrypoint()
def horizon_sweep() -> None:
    # Fills the context x horizon grid around baseline_comparison: frozen needs no
    # rerun because only the readout trains, which never backpropagates through time.
    spawn_group(
        {
            "ctx64-h32": {**SHORT_CONTEXT, "gradient_horizon": 32},
            "ctx64-h16": {**SHORT_CONTEXT, "gradient_horizon": 16},
            "ctx64-h8": {**SHORT_CONTEXT, "gradient_horizon": 8},
            "ctx256-h16": {**LONG_CONTEXT, "gradient_horizon": 16},
        },
        group="horizon-sweep",
    )
