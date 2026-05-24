"""Training script for QuillTransformer."""

import argparse
import math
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume training exactly (weights + optimizer + step + schedule)")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Load weights only, start fresh optimizer/step/LR schedule")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--no-auto-resume", action="store_true",
                        help="Do not auto-resume from latest checkpoint")
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config))
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    ckpt_cfg = config["checkpoints"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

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
    print(f"Model parameters: {model.count_parameters():,}")

    # Dataset
    train_bin = f"{data_cfg['processed_dir']}/train.bin"
    dataset = TextDataset(train_bin, seq_len=model_cfg["max_seq_len"])
    print(f"Dataset: {len(dataset):,} sequences")
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.95),
    )

    # LR schedule: warmup + cosine decay
    def lr_schedule(step):
        warmup = train_cfg["warmup_steps"]
        max_steps = train_cfg["max_steps"]
        if step < warmup:
            return max(step, 1) / warmup
        decay_ratio = (step - warmup) / max(1, max_steps - warmup)
        decay_ratio = min(decay_ratio, 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * decay_ratio))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)

    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg["mixed_precision"] and device == "cuda")

    ckpt_dir = Path(ckpt_cfg["dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load weights / resume
    start_step = 0
    if args.init_from:
        print(f"Initializing weights from {args.init_from} (fresh optimizer/schedule)")
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded weights from step {ckpt.get('step', '?')} — training from step 0")
    elif args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = ckpt["step"]
        for _ in range(start_step):
            scheduler.step()
        print(f"  Resumed at step {start_step}")
    elif not args.no_auto_resume:
        # Auto-resume from latest checkpoint if exists
        latest = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        if latest:
            auto = latest[-1]
            print(f"Auto-resuming from {auto}")
            ckpt = torch.load(auto, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = ckpt["step"]
            for _ in range(start_step):
                scheduler.step()
            print(f"  Resumed at step {start_step}")

    grad_accum = train_cfg["gradient_accumulation_steps"]
    max_steps = train_cfg["max_steps"]

    model.train()
    step = start_step
    running_loss = 0.0
    log_window = 0
    start_time = time.time()
    data_iter = iter(loader)

    print(f"\nTraining from step {step:,} to {max_steps:,} (grad accum = {grad_accum})")
    print(f"Effective batch size: {train_cfg['batch_size'] * grad_accum}")
    print("-" * 70)

    while step < max_steps:
        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=train_cfg["mixed_precision"] and device == "cuda"):
                _, loss = model(x, y)
                loss = loss / grad_accum

            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        step += 1
        running_loss += accum_loss
        log_window += 1

        # Logging
        if step % 100 == 0:
            avg_loss = running_loss / log_window
            elapsed = time.time() - start_time
            steps_done = step - start_step
            tokens_per_sec = (steps_done * train_cfg["batch_size"] * grad_accum * model_cfg["max_seq_len"]) / elapsed
            lr = scheduler.get_last_lr()[0]
            eta_sec = (max_steps - step) * elapsed / max(1, steps_done)
            eta_h = eta_sec / 3600
            vram = torch.cuda.memory_allocated() / 1024**3 if device == "cuda" else 0
            print(
                f"step {step:>6d}/{max_steps} | "
                f"loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | "
                f"tok/s {tokens_per_sec:,.0f} | "
                f"vram {vram:.1f}GB | "
                f"eta {eta_h:.1f}h"
            )
            running_loss = 0.0
            log_window = 0

        # Save checkpoint
        if step % train_cfg["save_interval"] == 0:
            ckpt_path = ckpt_dir / f"step_{step}.pt"
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            }, ckpt_path)
            print(f"  -> Saved checkpoint: {ckpt_path.name}")

            ckpts = sorted(ckpt_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
            for old in ckpts[:-ckpt_cfg["keep_last"]]:
                old.unlink()

    # Final save
    final_path = ckpt_dir / "final.pt"
    torch.save({
        "step": step,
        "model_state_dict": model.state_dict(),
        "config": config,
    }, final_path)

    total_time = time.time() - start_time
    print(f"\nTraining complete! {total_time / 3600:.2f} hours")
    print(f"Final model saved to {final_path}")


if __name__ == "__main__":
    main()
