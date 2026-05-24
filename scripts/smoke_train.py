"""Quick 100-step training smoke test — verify GPU + VRAM + loss decreasing."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import torch
from torch.utils.data import DataLoader

from src.model.transformer import QuillTransformer
from src.data.dataset import TextDataset


def main():
    config = yaml.safe_load(open("configs/default.yaml"))
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]

    assert torch.cuda.is_available(), "CUDA not available!"
    device = "cuda"
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Model
    model = QuillTransformer(
        vocab_size=model_cfg["vocab_size"],
        d_model=model_cfg["d_model"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        d_ff=model_cfg["d_ff"],
        max_seq_len=model_cfg["max_seq_len"],
        dropout=model_cfg["dropout"],
    ).to(device)
    print(f"Parameters: {model.count_parameters():,}")

    # Data
    dataset = TextDataset(f"{data_cfg['processed_dir']}/train.bin", seq_len=model_cfg["max_seq_len"])
    print(f"Dataset: {len(dataset):,} sequences")

    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,  # keep simple for smoke test
        pin_memory=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    scaler = torch.amp.GradScaler("cuda")

    # 100-step smoke training loop
    model.train()
    print("\n--- Starting smoke training (100 steps) ---")
    start = time.time()
    data_iter = iter(loader)

    for step in range(1, 101):
        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)

        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 10 == 0:
            vram = torch.cuda.memory_allocated() / 1024**3
            peak = torch.cuda.max_memory_allocated() / 1024**3
            elapsed = time.time() - start
            steps_per_sec = step / elapsed
            print(f"step {step:3d} | loss {loss.item():.4f} | VRAM {vram:.2f} GB (peak {peak:.2f}) | {steps_per_sec:.2f} steps/s")

    total = time.time() - start
    print(f"\nSmoke test complete: {total:.1f}s for 100 steps")
    print(f"Projected full run (50k steps): {total * 500 / 3600:.1f} hours")


if __name__ == "__main__":
    main()
