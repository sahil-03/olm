import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from language.autoregressive.config import Config
from language.common.oscillators import (
    ReadoutTransform,
    TokenDrive,
    build_readout_head,
    integrate,
)


class OscillatorLM(nn.Module):
    def __init__(self, config: Config, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        n_oscillators = config.n_oscillators
        self.coupling_raw = nn.Parameter(
            config.coupling_gain * torch.randn(n_oscillators, n_oscillators)
        )
        self.omega = nn.Parameter(torch.randn(n_oscillators))
        self.drive = TokenDrive(vocab_size, n_oscillators)
        self.transform = ReadoutTransform(config)
        self.readout = build_readout_head(config, vocab_size)

        if config.freeze_dynamics:
            for parameter in (self.coupling_raw, self.omega, self.drive.table):
                parameter.requires_grad_(False)

    def coupling(self) -> Tensor:
        coupling = self.coupling_raw - torch.diag_embed(self.coupling_raw.diagonal())
        return coupling / math.sqrt(self.config.n_oscillators)

    def initial_phases(self, batch_size: int) -> Tensor:
        return (
            torch.rand(batch_size, self.config.n_oscillators, device=self.omega.device)
            * 2.0
            * torch.pi
        )

    def logits(self, theta: Tensor) -> Tensor:
        return self.readout(self.transform(theta))

    def forward(
        self,
        tokens: Tensor,
        theta: Tensor | None = None,
        steps_per_token: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        if theta is None:
            theta = self.initial_phases(tokens.shape[0])
        steps = steps_per_token or self.config.steps_per_token
        dt = self.config.token_time / steps
        coupling = self.coupling()
        use_checkpoint = self.config.checkpoint_rollout and self.training

        outputs = []
        for t in range(tokens.shape[1]):
            u, v = self.drive(tokens[:, t])
            if use_checkpoint:
                theta = checkpoint(
                    integrate,
                    theta,
                    coupling,
                    self.omega,
                    u,
                    v,
                    steps,
                    dt,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                theta = integrate(theta, coupling, self.omega, u, v, steps, dt)
            outputs.append(self.logits(theta))
            is_cut = (t + 1) % self.config.gradient_horizon == 0
            if is_cut and t + 1 < tokens.shape[1]:
                # Phases keep their values, but gradients stop here so Jacobian
                # products can't grow across more than gradient_horizon tokens.
                # No cut after the last token, so the returned state keeps its graph.
                theta = theta.detach()
        return torch.stack(outputs, dim=1), theta

    @torch.no_grad()
    def generate(self, prompt: Tensor, length: int, temperature: float = 0.8) -> Tensor:
        logits, theta = self(prompt)
        generated = []
        for _ in range(length):
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)
            token = torch.multinomial(probs, 1)
            generated.append(token)
            logits, theta = self(token, theta)
        return torch.cat(generated, dim=1)
