# a01 — Dense autoregressive pool

## Summary

**Architecture.** One pool of N Kuramoto oscillators, densely coupled by a single
learned N×N matrix `K` (no self-coupling, scaled by 1/√N). Tokens arrive one at a
time. Each token drives the pool for `token_time` through a learned forcing term
`(u, v)`, and the phases at the end of that window predict the next token through a
readout on `(sin θ, cos θ)`.

```
dθ_i/dt = ω_i + Σ_j K_ij sin(θ_j − θ_i) + u_i(x_t) cos θ_i − v_i(x_t) sin θ_i
p(x_{t+1}) = softmax(Readout(sin θ, cos θ))
```

- **Knowledge** (what's true of language) lives in `K`, `ω`, the drive table and the
  readout, learned by gradient descent.
- **Memory** (what this sequence has said) lives in the phases `θ`.
- **Order** comes from time: tokens arrive in sequence, so no position encoding or
  coupling between positions is needed.

Training uses truncated backpropagation through time. The first `burn_in` positions
are left out of the loss while the phases warm up from random, and gradients stop
every `gradient_horizon` tokens.

**Best results so far** (char-level Tiny Shakespeare, 3k steps):
- linear readout, N=256: 3.352 val bits/char from `coupling_gain` 0 (frozen 3.441); at
  0.03 the trained dynamics beat the frozen control on 3/3 seeds by 0.053–0.081.
- MLP readout (256 hidden): 2.863, but its frozen control reaches 2.874.
- For reference, a GRU with the same state size (`models/b01_gru`) reaches 2.364.

**Diagnostics logged at each eval**
- `perturbation_growth`: per-token log growth of a tiny phase perturbation. Above 0
  is chaotic (gradients explode), below 0 is contracting (the pool forgets).
- `context_gain`: loss with 16 tokens of context minus loss with 64. Above 0 means
  the pool uses context beyond 16 tokens.
- `far_influence_kl`: how much replacing the token 64 back changes the prediction.
- `final_val_bits_per_char_10x_steps`: the same model integrated with 10× finer
  steps. A large gap means the model relies on Euler error, not the ODE.

**Post-hoc analysis** (`analysis.py`, writes `<run>/analysis.json`): loss given
exactly k = 1..64 characters of context, and the loss with the learned `K` removed.

---

## Log (newest first)

### 2026-12-09 — Coupling, drive, readout and scale sweeps

- **Code:** this folder, adding `drive_scale` (init std of the drive; default 0.71,
  unchanged behaviour) and `analysis.py` (uncommitted)
- **Entrypoints to reproduce:** `coupling_sweep`, `drive_sweep`, `readout_and_scale`
  (these runs were launched locally on MPS as `a01-final-*`; the GRU is
  `models/b01_gru`, entrypoint `baseline_dev`)
- **Setup:** `dev` preset with `separate_clip` on and `coupling_gain` 0.03 unless
  noted. "No K" is the trained model evaluated with `K` set to zero.

| Run | Trained | Frozen | λ trained | No K | Notes |
|---|---|---|---|---|---|
| gain 0.03, seeds 0/1/2 | 3.386 / 3.394 / 3.350 | 3.440 / 3.450 / 3.431 | +0.049 / +0.058 / +0.037 | 3.408 (s0) | |
| gain 0.03, global clip | 3.375 | | +0.055 | 3.404 | `separate_clip` off |
| gain 0.01 | 3.353 | 3.441 | +0.046 | | |
| gain 0 | **3.352** | 3.441 | +0.044 | 3.390 | frozen λ +0.010 |
| drive 0.09 | 3.407 | 4.585 | +0.032 | | frozen λ +0.005, dyn grad ≈ 4 |
| drive 0.18 | 3.388 | 4.226 | +0.031 | 3.950 | |
| drive 0.35 | 3.390 | 3.813 | +0.037 | | |
| drive 1.4 | 3.141 | **3.140** | +0.069 | 3.145 | dyn grad ≈ 4,400 |
| drive 2.8 | diverged (step 107) | 3.224 | | | frozen λ +0.185 |
| MLP readout 256 | **2.863** | 2.874 | +0.051 | 2.868 | 247k params |
| N=512 | 3.215 | 3.254 | +0.064 | 3.243 | 396k params |
| 8 Euler steps | 3.382 | | +0.051 | 3.411 | 10× finer steps: 3.385 |
| GRU 256 / 128 (b01) | 2.364 / 2.544 | | | | 268k / 87k params |

Context curve (bits/char given exactly k chars, k = 4 → 64): pools improve by
0.04–0.28, the GRU by 1.0. Pools flatten after 16–32 chars (8 at drive 1.4).

**Conclusion.**
1. **Weak initial coupling is the fix, not clipping.** The global clip at gain 0.03
   does as well as separate clipping, and gain 0 is best. Trained beats frozen on all
   three seeds (seed spread 0.01–0.02), so the 0.05–0.09 gain is real.
2. **A random K adds nothing to the reservoir** (frozen ≈ 3.44 for gain 0–0.1). The
   learned K is worth 0.03–0.04 at the default drive; most of the trained gain is in
   ω and the drive. At drive 0.18 the learned K is worth 0.56: there the oscillators
   depend on each other, and context helps out to 32 chars.
3. **Drive strength is a tradeoff.** Weak drive: bad reservoir, small gradients,
   coupling matters. Strong drive (1.4): best linear reservoir (3.140) but short
   context and untrainable dynamics (grad norm ≈ 4,400); 2.8 diverges.
4. **No long memory, and training restores chaos.** Context gain stays within
   −0.045..+0.017 nats. Frozen pools at weak coupling/drive start near λ ≈ 0, but
   every trained pool ends at λ ≈ +0.03..+0.07.
5. **The linear readout is a bottleneck (H4).** An MLP readout reaches 2.863, but
   its frozen control is within 0.011, so frozen controls must share the readout.
6. **Euler error is fixed by S=8 (H5)** at no cost in accuracy. N=512 helps (3.215).

**Next.**
- H1 properly: hold λ ≈ 0 *during* training (e.g. renormalise K's spectral radius
  after each step), since lowering it at init doesn't last.
- H2/H3 (timescales, input gates) are architecture changes: a new folder.

### 2026-11-13 — Clipping and coupling strength

- **Code:** this folder, adding `separate_clip` and `dynamics_lr_scale` (uncommitted)
- **Entrypoint to reproduce:** `clip_fix` (these runs were launched locally on MPS)
- **Setup:** `dev` preset as in the entry below, with `separate_clip` on: the
  dynamics (`K`, `ω`, drive) and the readout are each clipped to norm 1 on their own.

| Run | `coupling_gain` | Dynamics lr | Val bits/char | 10× finer steps | `perturbation_growth` | `context_gain` | `far_influence_kl` |
|---|---|---|---|---|---|---|---|
| global clip (previous entry) | 0.1 | 1× | 3.439 | 3.493 | +0.081 | −0.023 | 0.032 |
| frozen (previous entry) | 0.1 | — | 3.443 | 3.495 | +0.084 | −0.010 | 0.031 |
| `sep-clip` | 0.1 | 1× | 3.433 | 3.490 | +0.081 | +0.005 | 0.033 |
| `sep-clip-dynlr0.1` | 0.1 | 0.1× | 3.442 | 3.495 | +0.079 | −0.017 | 0.031 |
| **`sep-clip-gain0.03`** | 0.03 | 1× | **3.386** | 3.451 | +0.049 | +0.006 | 0.009 |
| `frozen-gain0.03` | 0.03 | — | 3.440 | 3.499 | +0.051 | −0.025 | 0.007 |

**Conclusion.**
1. **Clipping was not the main problem.** Separate clipping gains only 0.006 bits/char
   at gain 0.1. The readout's gradient norm is about 0.26, below the clip, so it now
   trains at full speed, but that barely helps. The dynamics' gradient norm is about
   260, so their update is still dominated by the clip.
2. **A lower dynamics lr does nothing**, consistent with the update already being set
   by the clip.
3. **Weaker coupling lets training help.** At gain 0.03 the trained model beats its
   own frozen control by 0.054 bits/char, the first case where training `K`, `ω` and
   the drive is clearly worth it. The reservoir itself is no better at 0.03 (3.440
   frozen against 3.443), so the gain comes from training.
4. **Memory is still short, and the pool is still chaotic.** `context_gain` is about
   0, and `perturbation_growth` is still +0.05 per token. The 10× finer-steps gap
   (about 0.06) hasn't closed either.
5. **Confound:** gain 0.03 was only run with separate clipping, so this doesn't show
   whether separate clipping is needed there. The flag stays off by default until it
   does.

**Next.**
- Push towards the edge of stability: sweep `coupling_gain` ∈ {0, 0.01, 0.03} and
  lower the drive scale (it sets how hard each token overwrites the phases). Aim for
  `perturbation_growth` ≈ 0 with `context_gain` > 0.
- Run gain 0.03 with the global clip, to settle whether `separate_clip` matters.

### 2026-11-13 — Reproduce the dev baseline with this code

- **Code:** this folder (uncommitted at the time of the run, on top of `9913ee9`)
- **Entrypoint to reproduce:** `reproduce_dev` (these two runs were launched
  locally with `train.py` on MPS, about 2 minutes each)
- **Setup:** `dev` preset, char-level Tiny Shakespeare, N=256, 2 Euler steps per
  token, `token_time` 1.0, `coupling_gain` 0.1, 3,000 steps, lr 1e-3, seed 0. The
  frozen arm changes only `freeze_dynamics`. The old frozen run also changed
  `coupling_gain` and `token_time`.

| Run | Val bits/char | 10× finer steps | `perturbation_growth` | `context_gain` | `far_influence_kl` | Mean grad norm (clip 1) |
|---|---|---|---|---|---|---|
| `a01-reproduce-dev-trained` | **3.439** | 3.493 | +0.081 | −0.023 | 0.032 | 138 |
| `a01-reproduce-dev-frozen` | 3.443 | 3.495 | +0.084 | −0.010 | 0.031 | 0.26 |
| bigram baseline | 3.611 | | | | | |

**Conclusion.**
1. **Training the dynamics adds almost nothing.** The frozen reservoir is within
   0.004 bits/char of the trained model. The old frozen run's 4.23 came from its
   different `coupling_gain` and `token_time`, not from freezing. The gain over the
   bigram here comes from the random reservoir plus a trained readout.
2. **The gradient through the dynamics is huge.** The mean norm is about 138
   against a clip of 1, compared with 0.26 when only the readout trains. Clipping
   by the global norm therefore also shrinks the readout's update by about 140×. So
   the trained arm may learn its readout far more slowly, not only fail to use `K`.
3. **No long memory.** `context_gain` is negative: 64 tokens of context predict
   slightly worse than 16. The pool is mildly chaotic (+0.08 per token, so a
   perturbation grows about 170× over 64 tokens), and it scrambles what it saw
   instead of keeping it.
4. **Part of the fit is Euler error.** Integrating 10× more finely costs about 0.05
   bits/char, so the model partly relies on the coarse 2-step discretisation.

**Next.**
- Make the dynamics trainable and stable before scaling up:
  - clip the dynamics and readout gradients separately, or give the dynamics a
    much lower lr;
  - lower `coupling_gain` and the drive scale, to move from chaotic towards the
    edge of stability (`perturbation_growth` ≈ 0).
- Then check that `context_gain` turns positive.
- Hold off on `phase1_lr_sweep` until trained beats frozen.

### 2026-11-13 — Prior results, from the earlier code

- **Code:** `language/autoregressive/` at commit `b1654ab`; this folder is a port of it.
- **Entrypoint to reproduce:** `reproduce_dev`
- **Setup:** char-level Tiny Shakespeare, N=256, 2 Euler steps per token,
  `token_time` 1.0, batch 64 × 64 tokens, 3,000 steps, lr 1e-3.

| Run | Dynamics | `coupling_gain` | `token_time` | Val bits/char |
|---|---|---|---|---|
| `dev-20261109-151403` | trained | 0.1 | 1.0 | **3.40** |
| `dev-20261109-151259` | frozen (reservoir) | 0.3 | 0.25 | 4.23 |
| bigram baseline | — | — | — | 3.58 (old code), 3.61 (this code) |

**Conclusion.** Training the dynamics matters: the frozen reservoir did worse than
a bigram model. The trained pool beats the bigram by only about 0.18 bits/char,
though, so it uses little context beyond the previous character or two. At the end
of training `perturbation_growth` was about +0.075 per token (mildly chaotic), and
the clipped gradient norms were about 100× the clip value. Memory, not capacity,
is the likely bottleneck.

**Next.** Rerun both arms with this code (`reproduce_dev`), then run
`phase1_lr_sweep` on TinyStories to compare against the 1M-parameter Transformer and
the diffusion model. Watch `context_gain` and `perturbation_growth`.
