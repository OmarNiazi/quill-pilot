"""Interactive REPL for talking to the trained QuillTransformer.

Usage:
    python scripts/chat.py                       # uses checkpoints/final.pt
    python scripts/chat.py --ckpt path/to.pt     # specific checkpoint
    python scripts/chat.py --tokens 80 --temp 0.9 --top-k 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.model.transformer import QuillTransformer
from src.data.tokenizer import load_tokenizer


def load_model(ckpt_path: str, device: str):
    print(f"Loading {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt["config"]["model"]

    model = QuillTransformer(
        vocab_size=mcfg["vocab_size"],
        d_model=mcfg["d_model"],
        n_heads=mcfg["n_heads"],
        n_layers=mcfg["n_layers"],
        d_ff=mcfg["d_ff"],
        max_seq_len=mcfg["max_seq_len"],
        dropout=0.0,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Trained for {ckpt.get('step', '?'):,} steps")
    return model, ckpt["config"]


def generate(model, tokenizer, prompt: str, device: str, max_new: int, temperature: float, top_k: int):
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=max_new, temperature=temperature, top_k=top_k)
    full = tokenizer.decode(out[0].tolist())
    # Return just the newly generated tail
    return full[len(prompt):] if full.startswith(prompt) else full


def main():
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=str(project_root / "checkpoints" / "final.pt"))
    parser.add_argument("--tokenizer", type=str, default=str(project_root / "data" / "processed" / "tokenizer.json"))
    parser.add_argument("--tokens", type=int, default=60, help="Max new tokens per generation")
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = load_tokenizer(args.tokenizer)
    model, _ = load_model(args.ckpt, device)

    tokens = args.tokens
    temperature = args.temp
    top_k = args.top_k

    print("\n" + "=" * 60)
    print("QuillPilot — interactive generation")
    print("=" * 60)
    print("Type a prompt and press Enter to get a continuation.")
    print("Commands:")
    print("  :tokens N     set max new tokens (current: {})".format(tokens))
    print("  :temp X       set temperature (current: {})".format(temperature))
    print("  :topk N       set top-k (current: {})".format(top_k))
    print("  :quit         exit")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not prompt.strip():
            continue

        # Commands
        if prompt.startswith(":"):
            parts = prompt[1:].split()
            cmd = parts[0].lower()
            if cmd in ("quit", "q", "exit"):
                print("Bye.")
                break
            elif cmd == "tokens" and len(parts) == 2:
                tokens = int(parts[1])
                print(f"[max tokens = {tokens}]")
            elif cmd == "temp" and len(parts) == 2:
                temperature = float(parts[1])
                print(f"[temperature = {temperature}]")
            elif cmd == "topk" and len(parts) == 2:
                top_k = int(parts[1])
                print(f"[top_k = {top_k}]")
            else:
                print("Unknown command. Try :tokens, :temp, :topk, :quit")
            continue

        completion = generate(model, tokenizer, prompt, device, tokens, temperature, top_k)
        print(f"\n{prompt}\033[92m{completion}\033[0m\n")


if __name__ == "__main__":
    main()
