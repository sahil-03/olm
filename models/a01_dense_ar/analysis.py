"""Post-hoc analysis of finished a01 runs (and the b01 GRU baselines), from best.pt:

uv run python -m models.a01_dense_ar.analysis runs/a01-... [runs/b01-... ...]

For each run it reports, on the validation split:
- context curve: loss at a target given exactly k preceding characters, k = 1..64,
  each from a state warmed up on unrelated text. Where the curve stops falling is
  how far back the model uses context.
- for a01 runs, ablations: the same model with its coupling K removed (no
  interaction between oscillators), and the size of K relative to its init.
Results go to <run>/analysis.json and are printed.
"""

import json
import math
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from language.common.data import load_data
from language.common.training import pick_device
from models.a01_dense_ar.config import Config
from models.a01_dense_ar.model import DenseOscillatorLM
from models.a01_dense_ar.train import evaluate, take

CONTEXTS = (1, 2, 4, 8, 16, 32, 64)


def load_model(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, Config]:
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    vocab_size = state["model"][
        "readout.weight" if "readout.weight" in state["model"] else "readout.2.weight"
    ].shape[0]
    if run_dir.name.startswith("b01"):
        # The GRU baseline shares the (tokens, state) -> (logits, state) interface.
        from models.b01_gru.config import Config as GRUConfig
        from models.b01_gru.model import GRULM

        config = GRUConfig(**state["config"])
        model = GRULM(config, vocab_size)
    else:
        config = Config(**state["config"])
        model = DenseOscillatorLM(config, vocab_size)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), config


@torch.no_grad()
def context_curve(
    model: torch.nn.Module,
    ids: Tensor,
    n_targets: int = 2048,
    warm: int = 64,
    seed: int = 4321,
) -> dict[int, float]:
    """Loss (nats) at the same targets given exactly k preceding tokens, for each k.
    The state first reads `warm` tokens of unrelated text, as in memory_metrics."""
    g = torch.Generator().manual_seed(seed)
    longest = max(CONTEXTS)
    targets = torch.randint(longest, len(ids), (n_targets,), generator=g)
    warm_starts = torch.randint(0, len(ids) - warm, (n_targets,), generator=g)
    init = None
    if isinstance(model, DenseOscillatorLM):
        n = model.config.n_oscillators
        init = (torch.rand(n_targets, n, generator=g) * 2 * math.pi).to(ids.device)

    def windows(starts: Tensor, length: int) -> Tensor:
        return take(ids, starts.unsqueeze(1) + torch.arange(length))

    _, warm_state = model(windows(warm_starts, warm), init)
    y = take(ids, targets).unsqueeze(1)
    curve = {}
    for k in CONTEXTS:
        logits, _ = model(windows(targets - k, k), warm_state)
        log_probs = F.log_softmax(logits[:, -1].float(), dim=-1)
        curve[k] = -log_probs.gather(1, y).mean().item()
    return curve


def analyse(run_dir: Path, device: torch.device) -> dict:
    model, config = load_model(run_dir, device)
    data = load_data(config, Path("data"), device)
    to_bpc = data.bits_per_char
    curve = context_curve(model, data.val)
    result = {
        "val_bits_per_char": to_bpc(evaluate(model, data.val, config))
        if isinstance(model, DenseOscillatorLM)
        else None,
        "context_curve_bits_per_char": {k: to_bpc(v) for k, v in curve.items()},
    }
    if isinstance(model, DenseOscillatorLM):
        k = model.coupling_raw.detach()
        off_diagonal = k - torch.diag_embed(k.diagonal())
        n = config.n_oscillators
        result["coupling_rms"] = (
            (off_diagonal.pow(2).sum() / (n * (n - 1))).sqrt().item()
        )
        result["coupling_rms_at_init"] = config.coupling_gain
        model.coupling_raw.data.zero_()  # ablation: oscillators no longer interact
        result["val_bits_per_char_no_coupling"] = to_bpc(
            evaluate(model, data.val, config)
        )
        result["context_curve_no_coupling"] = {
            k: to_bpc(v) for k, v in context_curve(model, data.val).items()
        }
    (run_dir / "analysis.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    device = pick_device("auto")
    for path in sys.argv[1:]:
        print(Path(path).name, json.dumps(analyse(Path(path), device)), flush=True)
