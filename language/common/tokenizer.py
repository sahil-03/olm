from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from typing import Any, Protocol, runtime_checkable

from tokenizers import Regex, decoders, models, pre_tokenizers, trainers
from tokenizers import Tokenizer as RustTokenizer

# GPT-2-style pre-tokenization: words keep their leading space; punctuation runs and
# whitespace are separate pieces. BPE merges never cross piece boundaries.
PIECE = re.compile(r" ?[A-Za-z]+| ?[^\sA-Za-z]+|\s+(?!\S)|\s+")


@runtime_checkable
class Tokenizer(Protocol):
    @property
    def vocab_size(self) -> int: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...
    def state(self) -> dict[str, Any]: ...


class CharTokenizer:
    def __init__(self, chars: list[str]) -> None:
        self.chars = chars
        self._to_id = {c: i for i, c in enumerate(chars)}

    @classmethod
    def fit(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self._to_id[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def state(self) -> dict[str, Any]:
        return {"kind": "CharTokenizer", "chars": self.chars}


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    merged, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class BPETokenizer:
    """Character-level BPE: starts from the text's characters and learns merges."""

    def __init__(self, chars: list[str], merges: list[tuple[int, int]]) -> None:
        self.chars = chars
        self.merges = merges
        self._to_id = {c: i for i, c in enumerate(chars)}
        self._rank = {pair: rank for rank, pair in enumerate(merges)}
        self.tokens = list(chars)  # token id -> string
        for a, b in merges:
            self.tokens.append(self.tokens[a] + self.tokens[b])
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def fit(
        cls, text: str, vocab_size: int, chars: list[str] | None = None
    ) -> BPETokenizer:
        """Learns merges on `text` until the vocabulary has `vocab_size` tokens.

        `chars` fixes the base alphabet (e.g. from the whole corpus, so text outside
        `text` never has an unknown character). Counting runs over distinct pieces
        weighted by frequency, so a Tiny Shakespeare fit is fast.
        """
        chars = chars or sorted(set(text))
        if vocab_size < len(chars):
            raise ValueError(f"vocab_size {vocab_size} < {len(chars)} characters")
        to_id = {c: i for i, c in enumerate(chars)}
        pieces = Counter(PIECE.findall(text))
        splits = {piece: [to_id[c] for c in piece] for piece in pieces}
        merges: list[tuple[int, int]] = []
        while len(chars) + len(merges) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for piece, frequency in pieces.items():
                ids = splits[piece]
                for pair in pairwise(ids):
                    counts[pair] += frequency
            if not counts:
                break  # every piece is a single token
            # Most frequent pair; ties go to the lowest ids, so fitting is deterministic.
            best = min(counts, key=lambda pair: (-counts[pair], pair))
            new_id = len(chars) + len(merges)
            merges.append(best)
            for piece, ids in splits.items():
                if len(ids) > 1:
                    splits[piece] = merge_pair(ids, best, new_id)
        return cls(chars, merges)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        ids = [self._to_id[c] for c in piece]
        while len(ids) > 1:
            # Apply the earliest-learned merge present, which reproduces training.
            pair = min(pairwise(ids), key=lambda p: self._rank.get(p, math.inf))
            if pair not in self._rank:
                break
            ids = merge_pair(ids, pair, len(self.chars) + self._rank[pair])
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for piece in PIECE.findall(text) for i in self._encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids)

    def state(self) -> dict[str, Any]:
        return {
            "kind": "BPETokenizer",
            "chars": self.chars,
            "merges": [list(pair) for pair in self.merges],
        }


class HFBPETokenizer:
    """The same scheme as BPETokenizer, fit and run by the Rust `tokenizers` library.

    Character-level BPE over PIECE splits (merges never cross pieces), plus special
    tokens such as an end-of-text marker. Fast enough for gigabytes of text.
    """

    def __init__(self, tokenizer: RustTokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        alphabet: list[str],
        special_tokens: list[str],
    ) -> HFBPETokenizer:
        """Learns merges on `texts`; every character must be in `alphabet`."""
        tokenizer = RustTokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.Split(
            Regex(PIECE.pattern), behavior="isolated"
        )
        tokenizer.decoder = decoders.Fuse()  # tokens concatenate back to the text
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            initial_alphabet=alphabet,
            limit_alphabet=len(alphabet),
            show_progress=False,
        )
        tokenizer.train_from_iterator(texts, trainer)
        return cls(tokenizer)

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> HFBPETokenizer:
        return cls(RustTokenizer.from_str(state["json"]))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def token_id(self, token: str) -> int:
        return self._tokenizer.token_to_id(token)

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tokenizer.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=False)

    def state(self) -> dict[str, Any]:
        return {"kind": "HFBPETokenizer", "json": self._tokenizer.to_str()}
