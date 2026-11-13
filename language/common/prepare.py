import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from language.common.tokenizer import HFBPETokenizer

SOURCE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
END_OF_TEXT = "<|endoftext|>"  # TinyStories' story separator; one special token
REPLACEMENT = "�"
RARE_CHAR_COUNT = 100
ENCODE_CHUNK = 20_000  # stories per encode_batch call
BIGRAM_CHUNK = 50_000_000  # tokens per bincount


def download(name: str, raw_dir: Path) -> Path:
    path = raw_dir / name
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        urllib.request.urlretrieve(f"{SOURCE}/{name}", partial)
        partial.replace(path)
    return path


def read_stories(path: Path, max_stories: int | None = None) -> list[str]:
    stories = [s.strip() for s in path.read_text(encoding="utf-8").split(END_OF_TEXT)]
    stories = [s for s in stories if s]
    return stories[:max_stories] if max_stories else stories


def char_counts(stories: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for story in stories:
        counts.update(story)
    return counts


def replace_chars(stories: list[str], keep: set[str]) -> list[str]:
    def clean(story: str) -> str:
        if all(c in keep for c in set(story)):
            return story
        return "".join(c if c in keep else REPLACEMENT for c in story)

    return [clean(story) for story in stories]


def write_tokens(
    stories: list[str], tokenizer: HFBPETokenizer, end_id: int, path: Path
) -> int:
    n_tokens = 0
    with open(path, "wb") as out:
        for start in range(0, len(stories), ENCODE_CHUNK):
            chunk = tokenizer.encode_batch(stories[start : start + ENCODE_CHUNK])
            ids = np.concatenate(
                [np.array([*story, end_id], dtype=np.uint16) for story in chunk]
            )
            ids.tofile(out)
            n_tokens += len(ids)
    return n_tokens


def bigram_nats(train_path: Path, val_path: Path, vocab_size: int) -> float:
    # Same estimator as data.bigram_nats (counts + 0.1, row-normalised), in chunks.
    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    counts = np.zeros(vocab_size * vocab_size, dtype=np.int64)
    for start in range(0, len(train) - 1, BIGRAM_CHUNK):
        chunk = train[start : start + BIGRAM_CHUNK + 1].astype(np.int64)
        pairs = chunk[:-1] * vocab_size + chunk[1:]
        counts += np.bincount(pairs, minlength=vocab_size * vocab_size)
    table = counts.reshape(vocab_size, vocab_size) + 0.1
    log_probs = np.log(table / table.sum(axis=1, keepdims=True))
    val = np.memmap(val_path, dtype=np.uint16, mode="r").astype(np.int64)
    return float(-log_probs[val[:-1], val[1:]].mean())


def prepare(
    out_dir: Path,
    vocab_size: int,
    raw_dir: Path,
    max_stories: int | None = None,
) -> dict:
    splits = {
        split: read_stories(download(name, raw_dir), max_stories)
        for split, name in FILES.items()
    }
    counts = char_counts(splits["train"])
    keep = {c for c, n in counts.items() if n >= RARE_CHAR_COUNT}
    splits = {split: replace_chars(stories, keep) for split, stories in splits.items()}
    alphabet = sorted(keep | {REPLACEMENT})

    tokenizer = HFBPETokenizer.fit(
        splits["train"], vocab_size, alphabet, special_tokens=[END_OF_TEXT]
    )
    end_id = tokenizer.token_id(END_OF_TEXT)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": SOURCE,
        "files": FILES,
        "max_stories": max_stories,
        "vocab_size": tokenizer.vocab_size,
        "end_of_text_id": end_id,
        "replaced_chars": sorted(set(counts) - keep),
    }
    for split, stories in splits.items():
        meta[f"{split}_stories"] = len(stories)
        meta[f"{split}_tokens"] = write_tokens(
            stories, tokenizer, end_id, out_dir / f"{split}.bin"
        )
        meta[f"{split}_chars"] = sum(len(s) + 1 for s in stories)  # +1: end marker
    meta["bigram_nats"] = bigram_nats(
        out_dir / "train.bin", out_dir / "val.bin", tokenizer.vocab_size
    )
    meta["tokenizer"] = tokenizer.state()
    (out_dir / "meta.json").write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k != "tokenizer"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/tinystories-raw"))
    parser.add_argument("--max-stories", type=int, default=None)
    args = parser.parse_args()
    summary = prepare(args.out, args.vocab_size, args.raw_dir, args.max_stories)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
