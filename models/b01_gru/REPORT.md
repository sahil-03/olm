# b01 — GRU baseline

## Summary

**Architecture.** Token embedding (64) → one GRU layer → linear readout. It shares
a01's interface (tokens and state in, logits and state out), burn-in, validation
windows and memory metrics, so its numbers compare directly with a01's.
`a01_dense_ar/analysis.py` also runs on these checkpoints.

**Best result:** 2.364 val bits/char on char-level Tiny Shakespeare (256 units,
268k params, 3k steps).

---

## Log (newest first)

### 2026-12-09 — Baselines for a01's dev runs

- **Code:** this folder (uncommitted)
- **Entrypoint to reproduce:** `baseline_dev` (runs were launched locally on MPS)
- **Setup:** `dev` preset: a01's dev recipe (batch 64 × 64 chars, lr 1e-3, cosine,
  3,000 steps, burn-in 16, global clip 1), seed 0.

| Run | Params | Val bits/char | `context_gain` | k=4 → 64 chars of context |
|---|---|---|---|---|
| `b01-baseline-dev-h256` | 268k | **2.364** | +0.042 | 3.390 → 2.404 |
| `b01-baseline-dev-h128` | 87k | 2.544 | +0.014 | 3.383 → 2.574 |
| a01 best (linear readout) | 132k | 3.140–3.352 | ≈ 0 | 3.45 → 3.38 |

**Conclusion.** Even with fewer parameters than the oscillator pool, the GRU is
about 0.6–0.8 bits/char better, and it gains 1.0 bits/char from context between 4
and 64 characters where the pool gains at most 0.28. The pool's gap is memory, not
state size.
