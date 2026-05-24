"""End-to-end data preparation: download -> clean -> tokenize -> binarize."""

import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.data.download import download_all
from src.data.clean import process_all
from src.data.tokenizer import train_tokenizer
from src.data.dataset import tokenize_corpus


def main():
    config = yaml.safe_load(open("configs/default.yaml"))
    data_cfg = config["data"]
    model_cfg = config["model"]

    raw_dir = data_cfg["raw_dir"]
    processed_dir = data_cfg["processed_dir"]
    corpus_path = f"{processed_dir}/corpus.txt"
    tokenizer_path = data_cfg["tokenizer_path"]
    train_bin_path = f"{processed_dir}/train.bin"

    # Step 1: Download from all sources
    print("=" * 60)
    print("STEP 1: Downloading (Gutenberg + HuggingFace + custom)")
    print("=" * 60)
    download_all(raw_dir)

    # Step 2: Clean & combine
    print("\n" + "=" * 60)
    print("STEP 2: Cleaning and combining text")
    print("=" * 60)
    process_all(raw_dir, corpus_path)

    # Step 3: Train tokenizer
    print("\n" + "=" * 60)
    print("STEP 3: Training BPE tokenizer")
    print("=" * 60)
    train_tokenizer(corpus_path, tokenizer_path, vocab_size=model_cfg["vocab_size"])

    # Step 4: Tokenize corpus to binary
    print("\n" + "=" * 60)
    print("STEP 4: Tokenizing corpus to binary")
    print("=" * 60)
    n_tokens = tokenize_corpus(corpus_path, tokenizer_path, train_bin_path)

    print("\n" + "=" * 60)
    print(f"Done! {n_tokens:,} tokens ready for training.")
    print("=" * 60)


if __name__ == "__main__":
    main()
