import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from language.common.config import BaseConfig
from language.common.tokenizer import (
    BPETokenizer,
    CharTokenizer,
    HFBPETokenizer,
    Tokenizer,
)


class TokenArray:
    """A uint16 token file held in CPU memory; indexing returns long tensors on
    `device`.

    Large prepared datasets stay off the GPU (TinyStories is ~1.4 GB as uint16):
    only sampled windows are copied there. The whole file is read once rather than
    memory-mapped, because random reads from a network volume are slow.
    """

    def __init__(self, path: Path, device: torch.device) -> None:
        self.array = np.fromfile(path, dtype=np.uint16)
        self.device = device

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, index: Tensor) -> Tensor:
        windows = self.array[index.cpu().numpy()].astype(np.int64)
        return torch.from_numpy(windows).to(self.device)


class Dataset(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokenizer: Tokenizer
    train: Tensor | TokenArray
    val: Tensor | TokenArray
    tokens_per_char: float
    bigram_nats: float  # validation loss of a smoothed train-split bigram model

    def bits_per_char(self, nats_per_token: float) -> float:
        return nats_per_token * self.tokens_per_char / math.log(2)


def bigram_nats(train: Tensor, val: Tensor, vocab_size: int) -> float:
    train, val = train.cpu(), val.cpu()
    pairs = torch.bincount(train[:-1] * vocab_size + train[1:], minlength=vocab_size**2)
    counts = pairs.reshape(vocab_size, vocab_size).float() + 0.1
    log_probs = (counts / counts.sum(dim=1, keepdim=True)).log()
    return -log_probs[val[:-1], val[1:]].mean().item()


def load_dataset(
    path: Path,
    device: torch.device,
    val_split_ratio: float = 0.2,
    *,
    tokenizer: Literal["char", "bpe"] = "char",
    vocab_size: int = 512,
) -> Dataset:
    """A raw text file, split by characters and tokenized at load time."""
    text = path.read_text(encoding="utf-8")
    # Split the text, not the tokens, so validation is the same text for every
    # tokenizer and bits_per_char compares across them.
    split_idx = int(len(text) * (1 - val_split_ratio))
    train_text, val_text = text[:split_idx], text[split_idx:]
    if tokenizer == "char":
        fitted: Tokenizer = CharTokenizer.fit(text)
    elif tokenizer == "bpe":
        # Merges come from the training text only; the alphabet from all of it.
        fitted = BPETokenizer.fit(train_text, vocab_size, chars=sorted(set(text)))
    else:
        raise ValueError(f"Unknown tokenizer: {tokenizer!r}")
    train = torch.tensor(fitted.encode(train_text), dtype=torch.long, device=device)
    val = torch.tensor(fitted.encode(val_text), dtype=torch.long, device=device)
    return Dataset(
        tokenizer=fitted,
        train=train,
        val=val,
        tokens_per_char=len(val) / len(val_text),  # bits_per_char is a val metric
        bigram_nats=bigram_nats(train, val, fitted.vocab_size),
    )


def load_prepared_dataset(directory: Path, device: torch.device) -> Dataset:
    """A directory written by language.common.prepare: token files + meta.json."""
    meta = json.loads((directory / "meta.json").read_text())
    return Dataset(
        tokenizer=HFBPETokenizer.from_state(meta["tokenizer"]),
        train=TokenArray(directory / "train.bin", device),
        val=TokenArray(directory / "val.bin", device),
        tokens_per_char=meta["val_tokens"] / meta["val_chars"],
        bigram_nats=meta["bigram_nats"],
    )


def prepared_name(dataset: str, vocab_size: int) -> str:
    return f"{dataset}-bpe{vocab_size}"


def load_data(config: BaseConfig, data_dir: Path, device: torch.device) -> Dataset:
    """The dataset a config names, from data_dir (raw text or prepared dirs)."""
    if config.dataset == "tinyshakespeare":
        return load_dataset(
            data_dir / "tinyshakespeare.txt",
            device,
            tokenizer=config.tokenizer,
            vocab_size=config.bpe_vocab_size,
        )
    name = prepared_name(config.dataset, config.bpe_vocab_size)
    return load_prepared_dataset(data_dir / name, device)


def sample_windows(
    ids: Tensor | TokenArray,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    starts = torch.randint(0, len(ids) - seq_len, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len + 1).unsqueeze(0)
    index = starts.unsqueeze(1) + offsets
    windows = ids[index] if isinstance(ids, TokenArray) else ids[index.to(ids.device)]
    return windows[:, :-1], windows[:, 1:]
