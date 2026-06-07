# Quill Pilot

I wanted to understand how text prediction actually works under the hood, so I trained a small transformer from scratch and wired it up to Obsidian as a writing assistant. It suggests words/sentences as you type, kind of like a local Copilot but for prose.

The model is small (~61M params), trained from scratch on public-domain books from Project Gutenberg plus a slice of filtered web and reference text (FineWeb-Edu, Wikipedia, OpenSubtitles). It's not going to blow anyone's mind with quality, but it works and it's fun to watch it try to finish your sentences.

## What's in here

- `src/` — model code (decoder-only transformer), data loading, training loop
- `scripts/` — scripts to download data, train the model, test things
- `server/` — a FastAPI server that loads the model and serves suggestions
- `obsidian-plugin/` — an Obsidian plugin that calls the server and shows ghost text inline
- `configs/` — training hyperparameters

## How to run it

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data and train

```bash
python scripts/prepare_data.py
python scripts/train.py
```

Training takes a while depending on your GPU. I used a single card with mixed precision.

### 3. Start the server

```bash
uvicorn server.main:app --host 127.0.0.1 --port 8765
```

You can point it to a different checkpoint with `QUILL_CHECKPOINT=path/to/model.pt`.

### 4. Use in Obsidian

Copy `obsidian-plugin/` into `.obsidian/plugins/quill-pilot/` in your vault, enable it, and start typing. Press Tab to accept a suggestion, Esc to dismiss.

## Model details

- Decoder-only transformer (RoPE, RMSNorm, SwiGLU), ~61M parameters
- 8 layers, 576 hidden, 9 attention heads, 1024 token context window
- 32k BPE vocabulary trained on the same corpus
- Trained ~43k steps with AdamW + cosine schedule, mixed precision

### Training run

- Hardware: single RTX 4070 Laptop GPU (8 GB)
- Wall-clock: ~10 hours
- Final training loss ≈ 3.27 (perplexity ≈ 26)

## Notes

This is a learning project. The code isn't production-grade and the model isn't particularly good. But building the whole pipeline end-to-end (tokenizer, model, training, server, editor plugin) was the point.
