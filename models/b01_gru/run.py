"""Modal entrypoints for b01_gru. Every entrypoint stays, so each REPORT.md entry
can name the one that reproduces it. Launch with:

uv run modal run -d -m models.b01_gru.run::<entrypoint>
"""

from language.experiments import A10G, Job, app, spawn_group

__all__ = ["app"]  # `modal run -m models.b01_gru.run` looks up `app`

ARCH = __package__  # "models.b01_gru"


@app.local_entrypoint()
def baseline_dev() -> None:
    """GRU baselines for a01's dev runs: the same state size (256) and a smaller
    one (128) with about as many parameters as the 132k-parameter pool."""
    spawn_group(
        {
            "h256": Job(ARCH, A10G),
            "h128": Job(ARCH, A10G, {"hidden_size": 128}),
        },
        group="b01-baseline-dev",
    )
