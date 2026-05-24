"""PyTorch dataset for training the language model."""

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

from src.data.tokenizer import load_tokenizer


class TextDataset(Dataset):
    """Memory-mapped token dataset for efficient training."""

    def __init__(self, tokens_path: str, seq_len: int):
        self.seq_len = seq_len
        self.tokens = np.memmap(tokens_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.tokens)

    def __len__(self):
        return (self.n_tokens - 1) // self.seq_len

    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        chunk = torch.from_numpy(self.tokens[start:end].astype(np.int64))
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def tokenize_corpus(
    corpus_path: str,
    tokenizer_path: str,
    output_path: str,
    read_chunk_mb: int = 10,
):
    """Tokenize corpus by reading in fixed-size chunks — never loads full file.

    Reads read_chunk_mb MB at a time, tokenizes, writes to binary, frees memory.
    """
    import os
    from tqdm import tqdm

    tokenizer = load_tokenizer(tokenizer_path)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    file_size = os.path.getsize(corpus_path)
    chunk_bytes = read_chunk_mb * 1024 * 1024
    n_chunks = (file_size + chunk_bytes - 1) // chunk_bytes

    print(f"Tokenizing {corpus_path} ({file_size / 1024**2:.0f} MB) in {read_chunk_mb} MB chunks...")

    total_tokens = 0
    leftover = ""

    with open(corpus_path, "r", encoding="utf-8", errors="replace") as f_in, \
         open(output_path, "wb") as f_out:

        for _ in tqdm(range(n_chunks), desc="Tokenizing", unit="chunk"):
            raw = f_in.read(chunk_bytes)
            if not raw:
                break

            text = leftover + raw

            # Keep incomplete last line as leftover for next chunk
            last_newline = text.rfind("\n")
            if last_newline != -1 and len(raw) == chunk_bytes:
                leftover = text[last_newline + 1:]
                text = text[:last_newline + 1]
            else:
                leftover = ""

            ids = tokenizer.encode(text).ids
            arr = np.array(ids, dtype=np.uint16)
            f_out.write(arr.tobytes())
            total_tokens += len(ids)

            del text, ids, arr  # explicit free

        # Flush leftover
        if leftover.strip():
            ids = tokenizer.encode(leftover).ids
            arr = np.array(ids, dtype=np.uint16)
            f_out.write(arr.tobytes())
            total_tokens += len(ids)

    print(f"Tokenized {total_tokens:,} tokens -> {output_path}")
    return total_tokens


if __name__ == "__main__":
    tokenize_corpus(
        "data/processed/corpus.txt",
        "data/processed/tokenizer.json",
        "data/processed/train.bin",
    )
