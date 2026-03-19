# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenAI's **Parameter Golf** challenge: train the best language model that fits in a **16MB artifact** (code bytes + int8+zlib compressed model, cap = 16,000,000 bytes) and trains in **under 10 minutes on 8xH100s**. Scored by **bits-per-byte (val_bpb)** on FineWeb validation — lower is better. Tokenizer-agnostic evaluation.

## Key Commands

### Download dataset (required before training)
```bash
python3 data/cached_challenge_fineweb.py --variant sp1024            # full (80 shards, 8B tokens)
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1  # small subset
```
Data lands in `./data/datasets/fineweb10B_sp1024/` and `./data/tokenizers/`.

### Train on CUDA (primary path — uses torchrun for distributed)
```bash
# Single GPU
RUN_ID=my_run torchrun --standalone --nproc_per_node=1 train_gpt.py

# 8xH100 (competition setting)
RUN_ID=my_run torchrun --standalone --nproc_per_node=8 train_gpt.py
```
Override hyperparameters via env vars (e.g., `ITERATIONS=200 VOCAB_SIZE=1024 MAX_WALLCLOCK_SECONDS=600`).

### Train on Apple Silicon (MLX — for local iteration)
```bash
RUN_ID=mlx_smoke ITERATIONS=200 TRAIN_BATCH_TOKENS=8192 VAL_LOSS_EVERY=0 VAL_BATCH_SIZE=8192 python3 train_gpt_mlx.py
```
For periodic validation during MLX runs, set `VAL_LOSS_EVERY=200`. MLX warmup steps (`WARMUP_STEPS`, default 20) prime compile graphs without updating parameters, then the token loader resets.

### Dependencies
```bash
pip install -r requirements.txt          # CUDA path (torch, sentencepiece, etc.)
pip install mlx numpy sentencepiece huggingface-hub datasets tqdm  # MLX path
```

### Key env vars with defaults
| Variable | Default | Notes |
|---|---|---|
| `DATA_PATH` | `./data/datasets/fineweb10B_sp1024` | Shard directory |
| `TOKENIZER_PATH` | `./data/tokenizers/fineweb_1024_bpe.model` | Must match dataset variant |
| `VOCAB_SIZE` | `1024` | Must match tokenizer |
| `NUM_LAYERS` | `9` | Encoder layers = N//2, decoder = N - N//2 |
| `MODEL_DIM` | `512` | |
| `NUM_HEADS` / `NUM_KV_HEADS` | `8` / `4` | GQA ratio |
| `TRAIN_SEQ_LEN` | `1024` | |
| `TRAIN_BATCH_TOKENS` | `524288` | Total tokens per optimizer step |
| `GRAD_ACCUM_STEPS` | `8` | CUDA: auto-set to 8/WORLD_SIZE |
| `MAX_WALLCLOCK_SECONDS` | `600` | Set to `0` for unlimited |
| `OUT_DIR` | `logs` | Logs written to `logs/<RUN_ID>.txt` |

## Architecture

Two parallel implementations of the same model and training loop:

- **`train_gpt.py`** — PyTorch + CUDA, DDP-based, `torch.compile`. The competition submission script.
- **`train_gpt_mlx.py`** — MLX equivalent for Apple Silicon local development.

Both scripts are self-contained single files (hard cap: 1500 lines each). They are **baseline starting points**, not SOTA — competitive submissions go in `/records`.

### Model (GPT class)
- Transformer with **encoder-decoder skip connections** (U-Net style): first half stores skip tensors, second half consumes them in reverse with learned `skip_weights`.
- GQA attention with RoPE, QK RMSNorm, learned `q_gain` per head.
- relu² MLP (ReLU then square).
- Per-block learned `attn_scale`, `mlp_scale`, and `resid_mix` (blends current hidden state with initial embedding `x0`).
- Logit softcap via `tanh(logits/cap) * cap`.
- Tied embeddings by default (saves parameters).

### Optimizer split
- **Muon** (Newton-Schulz orthogonalization) for 2D matrix params in transformer blocks.
- **Adam** for embeddings, scalar/control params (`attn_scale`, `mlp_scale`, `resid_mix`, `q_gain`, `skip_weights`).
- Wallclock-aware warmdown: learning rates decay when approaching the time cap.

### Post-training quantization
- Int8 quantization with per-row scales for 2D tensors, per-tensor scales for vectors.
- Small/control tensors kept as fp16 passthrough (those matching `CONTROL_TENSOR_NAME_PATTERNS` stay fp32; others downcast to fp16 if ≤65536 elements).
- Compressed with `zlib` level 9. The `final_int8_zlib_roundtrip` log line is the submission score.
- **Artifact size** = code bytes (from `train_gpt.py`) + compressed model bytes (the `.int8.ptz` file). Both values appear in `submission.json` as `bytes_code` and `bytes_total`.

### Evaluation (BPB)
- Tokenizer-agnostic: computes bits-per-byte using SentencePiece token→byte lookup tables.
- Validation always runs on the full fixed first-50k-document FineWeb validation set.
- Dataset/tokenizer pairing is validated via `data/manifest.json` — mismatches fail fast.

## Submission Structure

Submissions are PRs adding a folder under `records/`:
- `records/track_10min_16mb/` — leaderboard runs (must beat SOTA by ≥0.005 nats, reproducible in <10min on 8xH100)
- `records/track_non_record_16mb/` — non-record / unlimited compute runs

Each submission folder must contain: `README.md`, `submission.json`, the training log, and a working `train_gpt.py`.

## Important Constraints

- The 16MB cap is **decimal** (16,000,000 bytes), not 16 MiB.
- `WORLD_SIZE` must divide 8 (grad_accum_steps = 8 / world_size).
- `CONTROL_TENSOR_NAME_PATTERNS` determines which tensors stay fp32 and use Adam vs Muon.
- No network calls allowed during evaluation — artifact must be fully self-contained.
- Evaluation may take up to 10 additional minutes beyond the training time cap.
