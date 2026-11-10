import math
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from language.common.tokenizer import CharTokenizer, Tokenizer


class Dataset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokenizer: Tokenizer
    train: Tensor
    val: Tensor
    tokens_per_char: float

    def bits_per_char(self, nats_per_token: float) -> float:
        return nats_per_token * self.tokens_per_char / math.log(2)


def load_dataset(
    path: Path, device: torch.device, val_split_ratio: float = 0.2
) -> Dataset:
    text = path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer.fit(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long, device=device)
    split_idx = int(len(ids) * (1 - val_split_ratio))
    return Dataset(
        tokenizer=tokenizer,
        train=ids[:split_idx],
        val=ids[split_idx:],
        tokens_per_char=len(ids) / len(text),
    )


def sample_windows(
    ids: Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    starts = torch.randint(0, len(ids) - seq_len, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len + 1).unsqueeze(0)
    windows = ids[(starts.unsqueeze(1) + offsets).to(ids.device)]
    return windows[:, :-1], windows[:, 1:]
