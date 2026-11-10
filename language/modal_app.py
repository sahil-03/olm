from pathlib import Path

import modal

# Shared Modal infrastructure only. Each model family defines its own functions and
# entrypoints, e.g. language/autoregressive/experiments.py.

VOLUME_DIR = Path("/vol")
WANDB_PROJECT = "oscillator-lm"

app = modal.App("oscillator-lm")
volume = modal.Volume.from_name("oscillator-lm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync()
    .add_local_python_source("language")
)
