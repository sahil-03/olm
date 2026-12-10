"""Modal entrypoints for a01_dense_ar. Every entrypoint stays, so each REPORT.md
entry can name the one that reproduces it. Launch with:

uv run modal run -d -m models.a01_dense_ar.run::<entrypoint>
"""

from language.experiments import A10G, H100, TINYSTORIES_PHASE1, Job, app, spawn_group

__all__ = ["app"]  # `modal run -m models.a01_dense_ar.run` looks up `app`

ARCH = __package__  # "models.a01_dense_ar"


@app.local_entrypoint()
def smoke() -> None:
    """200 steps of the dev preset: checks the pipeline end to end."""
    quick = {"max_steps": 200, "eval_every": 100, "eval_batches": 4}
    spawn_group({"dev": Job(ARCH, A10G, quick)}, group="a01-smoke")


@app.local_entrypoint()
def reproduce_dev() -> None:
    """The 2026-11-09 Tiny Shakespeare runs (3.40 trained, 4.23 frozen), rebuilt
    here, so later entries start from a baseline measured with this code."""
    spawn_group(
        {
            "trained": Job(ARCH, A10G),
            "frozen": Job(ARCH, A10G, {"freeze_dynamics": True}),
        },
        group="a01-reproduce-dev",
    )


@app.local_entrypoint()
def phase1_lr_sweep(lrs: str = "1e-3,3e-3,1e-2", n_oscillators: int = 512) -> None:
    """TinyStories phase 1 (100M tokens, BPE-1024), comparable to the other models."""
    base = {**TINYSTORIES_PHASE1, "n_oscillators": n_oscillators}
    jobs = {
        f"lr{lr}": Job(ARCH, H100, {**base, "lr": float(lr)}, preset="base")
        for lr in lrs.split(",")
    }
    spawn_group(jobs, group=f"a01-phase1-n{n_oscillators}")


@app.local_entrypoint()
def clip_fix() -> None:
    """Separate gradient clipping for dynamics and readout (vs one global clip),
    with a lower dynamics lr and a weaker, less chaotic coupling."""
    sep = {"separate_clip": True}
    spawn_group(
        {
            "sep-clip": Job(ARCH, A10G, sep),
            "sep-clip-dynlr0.1": Job(ARCH, A10G, {**sep, "dynamics_lr_scale": 0.1}),
            "sep-clip-gain0.03": Job(ARCH, A10G, {**sep, "coupling_gain": 0.03}),
            "frozen-gain0.03": Job(
                ARCH, A10G, {**sep, "coupling_gain": 0.03, "freeze_dynamics": True}
            ),
        },
        group="a01-clip-fix",
    )


@app.local_entrypoint()
def coupling_sweep() -> None:
    """Weaker initial coupling (0.03, 0.01, 0), each with its frozen control; more
    seeds at 0.03; and 0.03 with the global clip, to see if separate_clip matters."""
    sep = {"separate_clip": True}
    jobs = {}
    for gain in (0.03, 0.01, 0.0):
        arm = {**sep, "coupling_gain": gain}
        jobs[f"gain{gain}"] = Job(ARCH, A10G, arm)
        jobs[f"gain{gain}-frozen"] = Job(ARCH, A10G, {**arm, "freeze_dynamics": True})
    for seed in (1, 2):
        arm = {**sep, "coupling_gain": 0.03}
        jobs[f"gain0.03-s{seed}"] = Job(ARCH, A10G, arm, seed=seed)
        frozen = {**arm, "freeze_dynamics": True}
        jobs[f"gain0.03-frozen-s{seed}"] = Job(ARCH, A10G, frozen, seed=seed)
    jobs["gain0.03-globalclip"] = Job(ARCH, A10G, {"coupling_gain": 0.03})
    spawn_group(jobs, group="a01-coupling-sweep")


@app.local_entrypoint()
def drive_sweep(scales: str = "0.09,0.18,0.35,1.4,2.8") -> None:
    """How hard each token pulls the phases (init std of the drive; default 0.71),
    at coupling 0.03, each with its frozen control."""
    jobs = {}
    for scale in scales.split(","):
        arm = {
            "separate_clip": True,
            "coupling_gain": 0.03,
            "drive_scale": float(scale),
        }
        jobs[f"drive{scale}"] = Job(ARCH, A10G, arm)
        jobs[f"drive{scale}-frozen"] = Job(ARCH, A10G, {**arm, "freeze_dynamics": True})
    spawn_group(jobs, group="a01-drive-sweep")


@app.local_entrypoint()
def readout_and_scale() -> None:
    """H4 and H5 at coupling 0.03: an MLP readout, 4x finer integration, and N=512
    (MLP and N=512 with frozen controls)."""
    base = {"separate_clip": True, "coupling_gain": 0.03}
    frozen = {"freeze_dynamics": True}
    mlp = {**base, "readout_hidden": 256}
    n512 = {**base, "n_oscillators": 512}
    spawn_group(
        {
            "mlp256": Job(ARCH, A10G, mlp),
            "mlp256-frozen": Job(ARCH, A10G, {**mlp, **frozen}),
            "steps8": Job(ARCH, A10G, {**base, "steps_per_token": 8}),
            "n512": Job(ARCH, A10G, n512),
            "n512-frozen": Job(ARCH, A10G, {**n512, **frozen}),
        },
        group="a01-readout-and-scale",
    )
