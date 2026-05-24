"""Smoke test: download 3 books, clean, tokenize, verify dataset loads."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.data.download import download_gutenberg, FANTASY_BOOK_IDS
from src.data.clean import process_all
from src.data.tokenizer import train_tokenizer
from src.data.dataset import tokenize_corpus, TextDataset
from src.model.transformer import QuillTransformer

import torch


def main():
    config = yaml.safe_load(open("configs/default.yaml"))
    data_cfg = config["data"]
    model_cfg = config["model"]

    test_dir = "data/raw"
    processed_dir = data_cfg["processed_dir"]
    corpus_path = f"{processed_dir}/corpus.txt"
    tokenizer_path = data_cfg["tokenizer_path"]
    train_bin = f"{processed_dir}/train.bin"

    # Step 1: Download just 3 books
    print("=" * 50)
    print("TEST: Downloading 3 books")
    print("=" * 50)
    test_ids = FANTASY_BOOK_IDS[:3]
    download_gutenberg.__wrapped__ if hasattr(download_gutenberg, '__wrapped__') else None

    from src.data.download import download_book
    out_path = Path(test_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    for bid in test_ids:
        f = out_path / f"pg{bid}.txt"
        if not f.exists():
            text = download_book(bid)
            if text:
                f.write_text(text, encoding="utf-8")
                print(f"  Downloaded pg{bid}: {len(text)//1024} KB")
        else:
            print(f"  pg{bid}: already exists")

    # Step 2: Clean
    print("\n" + "=" * 50)
    print("TEST: Cleaning text")
    print("=" * 50)
    process_all(test_dir, corpus_path)

    # Step 3: Train tokenizer
    print("\n" + "=" * 50)
    print("TEST: Training tokenizer (small vocab)")
    print("=" * 50)
    train_tokenizer(corpus_path, tokenizer_path, vocab_size=model_cfg["vocab_size"])

    # Step 4: Tokenize to binary
    print("\n" + "=" * 50)
    print("TEST: Tokenizing to binary")
    print("=" * 50)
    n_tokens = tokenize_corpus(corpus_path, tokenizer_path, train_bin)

    # Step 5: Load dataset and verify shapes
    print("\n" + "=" * 50)
    print("TEST: Loading dataset")
    print("=" * 50)
    ds = TextDataset(train_bin, seq_len=model_cfg["max_seq_len"])
    print(f"  Dataset length: {len(ds)} sequences")
    x, y = ds[0]
    print(f"  x shape: {x.shape}, y shape: {y.shape}")
    print(f"  x dtype: {x.dtype}, y dtype: {y.dtype}")

    # Step 6: Forward pass through model
    print("\n" + "=" * 50)
    print("TEST: Model forward pass")
    print("=" * 50)
    model = QuillTransformer(**model_cfg)
    print(f"  Parameters: {model.count_parameters():,}")

    x_batch = x.unsqueeze(0)  # (1, seq_len)
    y_batch = y.unsqueeze(0)
    logits, loss = model(x_batch, y_batch)
    print(f"  Logits shape: {logits.shape}")
    print(f"  Loss: {loss.item():.4f}")

    # Step 7: Test generation
    print("\n" + "=" * 50)
    print("TEST: Generation (10 tokens)")
    print("=" * 50)
    prompt = x[:10].unsqueeze(0)
    generated = model.generate(prompt, max_new_tokens=10)
    print(f"  Input tokens:     {prompt.shape[1]}")
    print(f"  Generated tokens: {generated.shape[1]}")

    from src.data.tokenizer import load_tokenizer
    tok = load_tokenizer(tokenizer_path)
    decoded = tok.decode(generated[0].tolist())
    print(f"  Decoded: {decoded[:200]}...")

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
