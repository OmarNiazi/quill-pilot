"""Train a BPE tokenizer on the corpus (streaming to keep RAM low)."""

import os
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders


def _stream_lines(corpus_path: str, max_bytes: int | None = None):
    """Yield lines from the corpus. If max_bytes is set, uniformly sample across the file.

    Samples via random line-skipping so the tokenizer sees a representative mix
    of all sources (Gutenberg, FineWeb, Wikipedia), not just what appears first.
    """
    import random

    file_size = os.path.getsize(corpus_path)
    if max_bytes is None or file_size <= max_bytes:
        # Read everything
        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line
        return

    # Keep each line with probability (max_bytes / file_size) so we end up
    # with approximately max_bytes total, uniformly sampled across the corpus
    keep_prob = max_bytes / file_size
    rng = random.Random(42)  # deterministic

    bytes_yielded = 0
    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if rng.random() < keep_prob:
                yield line
                bytes_yielded += len(line.encode("utf-8"))
                # Stop slightly past the target to guarantee we don't undershoot
                if bytes_yielded >= max_bytes * 1.1:
                    return


def train_tokenizer(
    corpus_path: str,
    output_path: str,
    vocab_size: int = 32000,
    sample_mb: int = 500,
):
    """Train a BPE tokenizer using a streaming iterator.

    For large corpora (>500 MB), training on a sample is both faster and
    has no meaningful quality impact — BPE merge rules converge well before
    that scale. Set sample_mb=None to use the full corpus.
    """
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|pad|>", "<|endoftext|>", "<|unk|>"],
        show_progress=True,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    file_mb = os.path.getsize(corpus_path) / (1024 * 1024)
    max_bytes = None
    if sample_mb is not None and file_mb > sample_mb:
        max_bytes = sample_mb * 1024 * 1024
        print(f"Training tokenizer on first {sample_mb} MB of {corpus_path} "
              f"(file is {file_mb:.0f} MB, vocab={vocab_size})")
    else:
        print(f"Training tokenizer on full {corpus_path} "
              f"({file_mb:.0f} MB, vocab={vocab_size})")

    # Stream line-by-line via iterator — RAM stays low
    tokenizer.train_from_iterator(
        _stream_lines(corpus_path, max_bytes=max_bytes),
        trainer=trainer,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    print(f"Tokenizer saved to {output_path}")

    return tokenizer


def load_tokenizer(path: str) -> Tokenizer:
    """Load a trained tokenizer."""
    return Tokenizer.from_file(path)


if __name__ == "__main__":
    train_tokenizer("data/processed/corpus.txt", "data/processed/tokenizer.json")
