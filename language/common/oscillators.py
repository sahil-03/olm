"""Kuramoto building blocks shared by every model family."""

import math

import torch
from torch import Tensor, nn

from language.common.config import BaseConfig


class TokenDrive(nn.Module):
    def __init__(self, vocab_size: int, n_oscillators: int) -> None:
        super().__init__()
        self.table = nn.Parameter(
            torch.randn(vocab_size, 2 * n_oscillators) * math.sqrt(0.5)
        )

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        u, v = self.table[tokens].chunk(2, dim=-1)
        return u, v


def integrate(
    theta: Tensor,
    coupling: Tensor,
    omega: Tensor,
    u: Tensor,
    v: Tensor,
    steps: int,
    dt: float,
) -> Tensor:
    # Euler steps of d(theta_i)/dt = omega_i + sum_j K_ij sin(theta_j - theta_i)
    # + u_i cos(theta_i) - v_i sin(theta_i), using the angle-difference identity.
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
    # 2*sin(d/2) stays accurate in fp32 for very small d, unlike 1 - cos(d).
    return (2.0 * torch.sin((a - b) / 2.0)).norm(dim=-1)


class ReadoutTransform(nn.Module):
    """
    Phases (batch, N) -> features (batch, 2N)

    Relativization removes the common rotation before the sin/cos encoding, so the
    features describe phases relative to the population. A linear head on
    relative phases can then use cos(theta_i - theta_j)-like information that it
    can't form from absolute sin/cos features.
    - "absolute": no relativization (the original readout).
    - "mean_relative": subtract the circular mean phase (Un-0's training default
      uses the arithmetic mean; see below).
    - "ref_oscillator": subtract oscillator 0's phase.
    """

    def __init__(self, config: BaseConfig) -> None:
        super().__init__()
        self.relativization = config.readout_relativization

    def forward(self, theta: Tensor) -> Tensor:
        if self.relativization == "mean_relative":
            mean = torch.atan2(
                torch.sin(theta).sum(dim=-1, keepdim=True),
                torch.cos(theta).sum(dim=-1, keepdim=True),
            )
            theta = theta - mean
        elif self.relativization == "ref_oscillator":
            theta = theta - theta[..., :1]
        return torch.cat([torch.sin(theta), torch.cos(theta)], dim=-1)


def build_readout_head(config: BaseConfig, vocab_size: int) -> nn.Module:
    # The last layer starts at zero, so every head begins with uniform logits.
    features = 2 * config.n_oscillators
    if config.readout_hidden == 0:
        head = nn.Linear(features, vocab_size)
        output = head
    else:
        hidden = nn.Linear(features, config.readout_hidden)
        # LeakyReLU(0.2) with matching Kaiming init, as in Un-0's decoder blocks.
        nn.init.kaiming_normal_(hidden.weight, a=0.2, nonlinearity="leaky_relu")
        nn.init.zeros_(hidden.bias)
        output = nn.Linear(config.readout_hidden, vocab_size)
        head = nn.Sequential(hidden, nn.LeakyReLU(0.2), output)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return head
