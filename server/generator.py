"""Text generator wrapper — loads any Quill Pilot checkpoint and serves suggestions.

The checkpoint is self-describing (stores its own model config), so the same
generator loads v1 baseline and v2 transparently — no config file required at
inference time. Just point it at a .pt file.
"""

from __future__ import annotations

import time
from pathlib import Path
from threading import Lock

import torch

from src.data.tokenizer import load_tokenizer
from src.model.transformer import QuillTransformer


class TextGenerator:
    """Singleton-style wrapper around a loaded QuillTransformer + tokenizer.

    Thread-safe for concurrent /suggest calls via an internal lock (the model
    itself is not re-entrant on a single GPU stream).
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        device: str = "auto",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self._lock = Lock()

        # Load tokenizer
        self.tokenizer = load_tokenizer(str(self.tokenizer_path))

        # Look up special-token ids (used for optional early stop)
        vocab = self.tokenizer.get_vocab()
        self.eot_id = vocab.get("<|endoftext|>")
        self.pad_id = vocab.get("<|pad|>")

        # Load checkpoint and rebuild model from its embedded config
        ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        mcfg = ckpt["config"]["model"]

        self.model = QuillTransformer(
            vocab_size=mcfg["vocab_size"],
            d_model=mcfg["d_model"],
            n_heads=mcfg["n_heads"],
            n_layers=mcfg["n_layers"],
            d_ff=mcfg["d_ff"],
            max_seq_len=mcfg["max_seq_len"],
            dropout=0.0,  # disable dropout at inference
        ).to(device)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.max_seq_len = mcfg["max_seq_len"]
        self.trained_steps = int(ckpt.get("step", 0))
        self.n_params = self.model.count_parameters()
        self.model_config = mcfg

    # --------------------------------------------------------------------- #
    # Core generation
    # --------------------------------------------------------------------- #

    # Strings that signal the model has drifted into Wikipedia-article mode.
    # If any of these appear in the generated tail, stop immediately so the
    # Obsidian ghost-text doesn't surface Wikipedia bibliography junk.
    WIKI_STOP_STRINGS = (
        "\nReferences",
        "\nBibliography",
        "\nExternal links",
        "\nSee also",
        "\n== ",
        "\n=== ",
        "ISBN ",
        "eds.,",
        "editors:",
        "doi:",
        "retrieved from",
        "Wikipedia",
    )

    def generate(
        self,
        prefix: str,
        max_new_tokens: int = 30,
        temperature: float = 0.85,
        top_k: int = 0,          # 0 = disabled; top_p handles filtering
        top_p: float = 0.92,     # nucleus sampling — main filter
        repetition_penalty: float = 1.25,
        repetition_window: int = 96,
        stop_at_eot: bool = True,
        apply_wiki_stops: bool = True,
    ) -> dict:
        """Generate a continuation for the given prefix.

        Returns a dict with:
            suggestion        (str) — only the newly generated text
            tokens_generated  (int)
            ms                (float) — wallclock milliseconds
            truncated_prefix  (bool) — whether the prefix was clipped to fit
            stop_reason       (str) — "max_tokens" | "eot" | "wiki_drift"
        """
        if not prefix:
            return {
                "suggestion": "",
                "tokens_generated": 0,
                "ms": 0.0,
                "truncated_prefix": False,
                "stop_reason": "empty_prefix",
            }

        # Clamp generation knobs to sane ranges (defensive — untrusted input from plugin)
        max_new_tokens = max(1, min(int(max_new_tokens), 256))
        temperature = max(0.05, min(float(temperature), 2.0))
        top_k = max(0, min(int(top_k), 200))
        top_p = max(0.0, min(float(top_p), 1.0))
        repetition_penalty = max(1.0, min(float(repetition_penalty), 2.0))
        repetition_window = max(0, min(int(repetition_window), 512))

        t0 = time.time()

        # Encode prefix and left-truncate if needed so we keep room for new tokens
        prefix_ids = self.tokenizer.encode(prefix).ids
        max_prefix_len = max(1, self.max_seq_len - max_new_tokens)
        truncated = len(prefix_ids) > max_prefix_len
        if truncated:
            prefix_ids = prefix_ids[-max_prefix_len:]

        x = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)

        with self._lock, torch.no_grad():
            out, stop_reason = self._generate_with_sampling(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                repetition_window=repetition_window,
                stop_at_eot=stop_at_eot,
                apply_wiki_stops=apply_wiki_stops,
            )

        new_ids = out[0, len(prefix_ids):].tolist()
        suggestion = self.tokenizer.decode(new_ids)

        return {
            "suggestion": suggestion,
            "tokens_generated": len(new_ids),
            "ms": (time.time() - t0) * 1000.0,
            "truncated_prefix": truncated,
            "stop_reason": stop_reason,
        }

    def _generate_with_sampling(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        repetition_window: int,
        stop_at_eot: bool,
        apply_wiki_stops: bool,
    ) -> tuple[torch.Tensor, str]:
        import torch.nn.functional as F

        start_len = idx.size(1)
        stop_reason = "max_tokens"

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :]

            # --- repetition penalty over recent window -----------------
            if repetition_penalty > 1.0 and repetition_window > 0:
                recent_ids = idx[0, -repetition_window:].tolist()
                seen = set(recent_ids)
                if seen:
                    vec = logits[0]
                    for t in seen:
                        v = vec[t]
                        vec[t] = v / repetition_penalty if v > 0 else v * repetition_penalty

            logits = logits / temperature

            # --- top-k filter (optional) ------------------------------
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # --- top-p (nucleus) filter -------------------------------
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = probs.cumsum(dim=-1)
                remove_mask = cum > top_p
                # always keep the top token
                remove_mask[..., 0] = False
                sorted_logits[remove_mask] = float("-inf")
                # scatter back to original positions
                new_logits = torch.full_like(logits, float("-inf"))
                new_logits.scatter_(-1, sorted_idx, sorted_logits)
                logits = new_logits

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)

            # --- stop conditions --------------------------------------
            if stop_at_eot and self.eot_id is not None and int(next_token.item()) == self.eot_id:
                stop_reason = "eot"
                break

            # Wiki-stop check: only decode a rolling tail (last ~20 tokens) rather
            # than the full generation — keeps this O(1) per step instead of O(n).
            if apply_wiki_stops and (idx.size(1) - start_len) % 4 == 0:
                tail_start = max(start_len, idx.size(1) - 20)
                tail_text = self.tokenizer.decode(idx[0, tail_start:].tolist())
                hit = next((s for s in self.WIKI_STOP_STRINGS if s in tail_text), None)
                if hit is not None:
                    # Find where the stop string started in the FULL generated text,
                    # trim everything from there on.
                    full_text = self.tokenizer.decode(idx[0, start_len:].tolist())
                    cut = full_text.find(hit)
                    if cut >= 0:
                        trimmed_ids = self.tokenizer.encode(full_text[:cut]).ids
                        idx = torch.cat(
                            [idx[:, :start_len],
                             torch.tensor([trimmed_ids], dtype=torch.long, device=idx.device)],
                            dim=1,
                        )
                    stop_reason = "wiki_drift"
                    break

        return idx, stop_reason

    def _generate_with_early_stop(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        stop_at_eot: bool,
    ) -> torch.Tensor:
        """Mirrors QuillTransformer.generate() but supports early-stop on <|endoftext|>."""
        import torch.nn.functional as F

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k > 0:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)

            if stop_at_eot and self.eot_id is not None and int(next_token.item()) == self.eot_id:
                break

        return idx

    # --------------------------------------------------------------------- 
    # Metadata
    # --------------------------------------------------------------------- #

    def info(self) -> dict:
        return {
            "checkpoint": str(self.checkpoint_path),
            "tokenizer": str(self.tokenizer_path),
            "device": self.device,
            "params": self.n_params,
            "trained_steps": self.trained_steps,
            "max_seq_len": self.max_seq_len,
            "model_config": self.model_config,
        }
