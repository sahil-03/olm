import math

import torch
from torch import Tensor
from torch.nn import functional as F

from language.autoregressive.model import OscillatorLM
from language.common.oscillators import phase_distance


def growth_rate(
    model: OscillatorLM, theta: Tensor, tokens: Tensor, eps: float = 1e-3
) -> Tensor:
    """Mean per-token log growth of a small phase perturbation, differentiable."""
    perturbed = theta + eps * torch.randn_like(theta)
    _, end = model(tokens.repeat(2, 1), torch.cat([theta, perturbed]))
    end, end_perturbed = end.chunk(2)
    start = phase_distance(theta, perturbed)
    growth = phase_distance(end, end_perturbed).log() - start.log()
    return growth.mean() / tokens.shape[1]


@torch.no_grad()
def perturbation_growth(
    model: OscillatorLM, tokens: Tensor, horizon: int = 32
) -> float:
    burn_in = model.config.burn_in
    _, theta = model(tokens[:, :burn_in])
    return growth_rate(model, theta, tokens[:, burn_in : burn_in + horizon]).item()


@torch.no_grad()
def memory_metrics(
    model: OscillatorLM,
    ids: Tensor,
    n_targets: int = 2048,
    warm: int = 64,
    short: int = 16,
    long: int = 64,
    seed: int = 4321,
) -> dict[str, float]:
    """Does context beyond `short` chars help, and does a char `long` back matter?

    Each target first gets `warm` chars of unrelated text so its phases start in a
    typical state; targets, warm-up text and start phases are identical every eval.
    """
    g = torch.Generator().manual_seed(seed)
    vocab_size = model.drive.table.shape[0]
    targets = torch.randint(long, len(ids), (n_targets,), generator=g)
    warm_starts = torch.randint(0, len(ids) - warm, (n_targets,), generator=g)
    replacement = torch.randint(0, vocab_size, (n_targets,), generator=g)
    init = torch.rand(n_targets, model.config.n_oscillators, generator=g) * 2 * math.pi

    def windows(starts: Tensor, length: int) -> Tensor:
        return ids[(starts.unsqueeze(1) + torch.arange(length)).to(ids.device)]

    _, warm_theta = model(windows(warm_starts, warm), init.to(ids.device))

    def final_logprobs(context: Tensor) -> Tensor:
        logits, _ = model(context, warm_theta)
        return F.log_softmax(logits[:, -1].float(), dim=-1)

    y = ids[targets.to(ids.device)].unsqueeze(1)
    short_lp = final_logprobs(windows(targets - short, short))
    long_context = windows(targets - long, long)
    long_lp = final_logprobs(long_context)
    edited = long_context.clone()
    edited[:, 0] = replacement.to(ids.device)  # the char exactly `long` back
    edited_lp = final_logprobs(edited)

    short_loss = -short_lp.gather(1, y).mean().item()
    long_loss = -long_lp.gather(1, y).mean().item()
    far_kl = (long_lp.exp() * (long_lp - edited_lp)).sum(dim=-1).mean().item()
    return {
        f"loss_ctx{short}": short_loss,
        f"loss_ctx{long}": long_loss,
        "context_gain": short_loss - long_loss,  # > 0: chars beyond `short` help
        "far_influence_kl": far_kl,
    }
