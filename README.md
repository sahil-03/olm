# Kuramoto Oscillator Language Models

This project asks whether language modeling can run inside coupled-oscillator dynamics.
Each model is a pool of Kuramoto oscillators whose phases evolve under a learned
coupling matrix `K`, learned natural frequencies `ω`, and a learned drive from each
input token. A readout on the phases predicts the next token. Everything is simulated
in PyTorch, but the oscillator part is meant to map onto physical oscillator hardware.

```
dθ_i/dt = ω_i + Σ_j K_ij sin(θ_j − θ_i) + u_i(x_t) cos θ_i − v_i(x_t) sin θ_i
p(x_{t+1}) = softmax(Readout(sin θ, cos θ))
```

## Layout

- `language/common/` holds the shared config, data loading, tokenizers, and training utilities.
- `language/experiments.py` and `language/modal_app.py` are the shared Modal scaffold for cloud runs.
- `models/<id>_<name>/` holds one architecture each, with `config.py` (presets),
  `model.py`, `train.py` (a resumable trainer), `run.py` (Modal entrypoints), and
  `REPORT.md` (a dated log of results).
  - `a01_dense_ar` is a single densely coupled pool that reads text one character at a time.
  - `b01_gru` is a GRU baseline with the same interface, so their numbers compare directly.

Each `REPORT.md` opens with a summary of the architecture and its best results. Every
log entry names the entrypoint that reproduces it.

## Reproducing the results

Install dependencies with [uv](https://docs.astral.sh/uv/) and download Tiny Shakespeare
into `data/`.

```bash
uv sync
```

```bash
mkdir -p data && curl -L -o data/tinyshakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

Train locally. The device is picked automatically (CUDA, MPS, or CPU), and the `dev`
preset is character-level Tiny Shakespeare for 3,000 steps, which takes a few minutes on
a laptop. Every config field is also a command-line flag.

```bash
uv run python -m models.a01_dense_ar.train --preset dev --coupling-gain 0.03 --separate-clip
```

```bash
uv run python -m models.b01_gru.train --preset dev
```

Add `--freeze-dynamics` to an a01 run for its frozen-dynamics control, and `--seed` to
change the seed. Each run writes its config, metrics, and checkpoints to `runs/<run-name>/`.
Passing the same `--run-name` again resumes an unfinished run.

Analyze finished runs. This measures loss against context length and, for oscillator
pools, the cost of removing the learned coupling. It writes `analysis.json` into each run.

```bash
uv run python -m models.a01_dense_ar.analysis runs/<a01-run> runs/<b01-run>
```

Run a sweep on Modal. This needs a Modal account, a `oscillator-lm` volume holding the
data, and a `oscillator-lm-wandb` secret with a Weights & Biases key.

```bash
uv run modal volume put oscillator-lm data/tinyshakespeare.txt data/tinyshakespeare.txt
```

```bash
uv run modal run -d -m models.a01_dense_ar.run::coupling_sweep
```

The entrypoints behind the current results are `coupling_sweep`, `drive_sweep`, and
`readout_and_scale` in `models/a01_dense_ar/run.py`, and `baseline_dev` in
`models/b01_gru/run.py`.
