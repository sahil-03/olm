"""One densely coupled Kuramoto pool, read out after every token.

Tokens arrive one at a time. Each token x_t drives the pool for token_time:

    d(theta_i)/dt = omega_i + sum_j K_ij sin(theta_j - theta_i)
                    + u_i(x_t) cos(theta_i) - v_i(x_t) sin(theta_i)

and the phases at the end of the window predict x_{t+1} through
softmax(Readout(sin theta, cos theta)).

Knowledge lives in the parameters (K, omega, the drive table, the readout).
Memory of the sequence so far lives in the phases theta.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.a01_dense_ar.config import Config


def integrate(
    theta: Tensor,
    coupling: Tensor,
    omega: Tensor,
    u: Tensor,
    v: Tensor,
    steps: int,
    dt: float,
) -> Tensor:
    # Euler steps of the equation above. With the angle-difference identity,
    # sum_j K_ij sin(theta_j - theta_i) = cos(theta_i) (K sin theta)_i
    #                                   - sin(theta_i) (K cos theta)_i,
    # so each step is two N x N matmuls.
    for _ in range(steps):
        sin_theta = torch.sin(theta)
        cos_theta = torch.cos(theta)
        velocity = (
            omega
            + cos_theta * (sin_theta @ coupling.T + u)
            - sin_theta * (cos_theta @ coupling.T + v)
        )
        theta = theta + dt * velocity
    return theta


def phase_distance(a: Tensor, b: Tensor) -> Tensor:
    # 2 sin(d/2) stays accurate in fp32 for very small d, unlike 1 - cos(d).
    return (2.0 * torch.sin((a - b) / 2.0)).norm(dim=-1)


def build_readout(config: Config, vocab_size: int) -> nn.Module:
    # The last layer starts at zero, so the model begins with uniform logits.
    features = 2 * config.n_oscillators
    if config.readout_hidden == 0:
        head = output = nn.Linear(features, vocab_size)
    else:
        hidden = nn.Linear(features, config.readout_hidden)
        nn.init.kaiming_normal_(hidden.weight, a=0.2, nonlinearity="leaky_relu")
        nn.init.zeros_(hidden.bias)
        output = nn.Linear(config.readout_hidden, vocab_size)
        head = nn.Sequential(hidden, nn.LeakyReLU(0.2), output)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return head


class DenseOscillatorLM(nn.Module):
    def __init__(self, config: Config, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        n = config.n_oscillators
        self.coupling_raw = nn.Parameter(config.coupling_gain * torch.randn(n, n))
        self.omega = nn.Parameter(torch.randn(n))
        # Each token's drive (u, v): the cos and sin parts of a forcing term.
        self.drive = nn.Parameter(torch.randn(vocab_size, 2 * n) * config.drive_scale)
        self.readout = build_readout(config, vocab_size)
        if config.freeze_dynamics:
            for parameter in self.dynamics_parameters():
                parameter.requires_grad_(False)

    def dynamics_parameters(self) -> list[nn.Parameter]:
        return [self.coupling_raw, self.omega, self.drive]

    def lr_scales(self) -> dict[int, float]:
        # Read by build_optimizer: id(parameter) -> lr multiple of config.lr.
        scale = self.config.dynamics_lr_scale
        return {id(p): scale for p in self.dynamics_parameters()}

    def coupling(self) -> Tensor:
        # No self-coupling (sin(theta_i - theta_i) = 0 anyway); 1/sqrt(N) keeps the
        # summed input O(1) as N grows.
        k = self.coupling_raw - torch.diag_embed(self.coupling_raw.diagonal())
        return k / math.sqrt(self.config.n_oscillators)

    def initial_phases(self, batch_size: int) -> Tensor:
        n = self.config.n_oscillators
        return torch.rand(batch_size, n, device=self.omega.device) * 2.0 * math.pi

    def logits(self, theta: Tensor) -> Tensor:
        return self.readout(torch.cat([torch.sin(theta), torch.cos(theta)], dim=-1))

    def forward(
        self,
        tokens: Tensor,
        theta: Tensor | None = None,
        steps_per_token: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """tokens (batch, T) -> logits (batch, T, vocab) for each next token, and
        the final phases (batch, N), which continue the sequence if passed back."""
        if theta is None:
            theta = self.initial_phases(tokens.shape[0])
        steps = steps_per_token or self.config.steps_per_token
        dt = self.config.token_time / steps
        coupling = self.coupling()
        use_checkpoint = self.config.checkpoint_rollout and self.training

        outputs = []
        for t in range(tokens.shape[1]):
            u, v = self.drive[tokens[:, t]].chunk(2, dim=-1)
            step_args = (theta, coupling, self.omega, u, v, steps, dt)
            if use_checkpoint:
                theta = checkpoint(
                    integrate, *step_args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                theta = integrate(*step_args)
            outputs.append(self.logits(theta))
            is_cut = (t + 1) % self.config.gradient_horizon == 0
            if is_cut and t + 1 < tokens.shape[1]:
                # Phases keep their values, but gradients stop here so Jacobian
                # products can't grow across more than gradient_horizon tokens.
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


@torch.no_grad()
def perturbation_growth(
    model: DenseOscillatorLM, tokens: Tensor, horizon: int = 32, eps: float = 1e-3
) -> float:
    """Mean per-token log growth of a tiny phase perturbation (a Lyapunov estimate).
    > 0: chaotic, nearby states diverge; < 0: contracting, the pool forgets."""
    burn_in = model.config.burn_in
    _, theta = model(tokens[:, :burn_in])
    perturbed = theta + eps * torch.randn_like(theta)
    window = tokens[:, burn_in : burn_in + horizon]
    _, end = model(window.repeat(2, 1), torch.cat([theta, perturbed]))
    end, end_perturbed = end.chunk(2)
    growth = (
        phase_distance(end, end_perturbed).log()
        - phase_distance(theta, perturbed).log()
    )
    return (growth.mean() / window.shape[1]).item()
