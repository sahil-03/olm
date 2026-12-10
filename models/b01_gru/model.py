"""A GRU language model: the digital baseline for a01's oscillator pool.

It has the same interface as a01 (tokens and an optional state in, logits and the
final state out), so both are trained and evaluated by the same procedure. With
hidden_size = n_oscillators the two carry the same amount of state between tokens.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.b01_gru.config import Config


class GRULM(nn.Module):
    def __init__(self, config: Config, vocab_size: int) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(vocab_size, config.embed_size)
        self.gru = nn.GRU(config.embed_size, config.hidden_size, batch_first=True)
        self.readout = nn.Linear(config.hidden_size, vocab_size)

    def initial_state(self, batch_size: int) -> Tensor:
        return torch.zeros(
            1, batch_size, self.config.hidden_size, device=self.embed.weight.device
        )

    def forward(
        self, tokens: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """tokens (batch, T) -> logits (batch, T, vocab) for each next token, and
        the final state (1, batch, hidden), which continues the sequence if passed back."""
        if state is None:
            state = self.initial_state(tokens.shape[0])
        hidden, state = self.gru(self.embed(tokens), state)
        return self.readout(hidden), state

    @torch.no_grad()
    def generate(self, prompt: Tensor, length: int, temperature: float = 0.8) -> Tensor:
        logits, state = self(prompt)
        generated = []
        for _ in range(length):
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)
            token = torch.multinomial(probs, 1)
            generated.append(token)
            logits, state = self(token, state)
        return torch.cat(generated, dim=1)
