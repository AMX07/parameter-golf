# Parameter Golf: Leaderboard Evolution

A component-by-component map of how the training script has changed from
[Karpathy's `nanoGPT`](https://github.com/karpathy/nanogpt) → the
challenge baseline (`train_gpt.py`) → each entry on the current
[leaderboard](README.md).

The column legend used throughout this doc:

| Tag | Component |
|---|---|
| `ARCH` | Model architecture (blocks, attention, MLP, embeddings, positional info) |
| `OPT`  | Optimizer choice / parameter-group split |
| `SCHED`| LR / momentum / warmup / warmdown / wallclock schedule |
| `HP`   | Shape & batching hyperparameters (depth, width, vocab, seq len, batch) |
| `DATA` | Dataset / tokenizer / shard pipeline |
| `LOOP` | Training loop, DDP, `torch.compile`, grad accum |
| `QUANT`| Post-training quantization & artifact compression |
| `EVAL` | Validation procedure / BPB computation |
| `BUDGET`| Compute / wallclock constraint |

---

## Stage 0 — Karpathy `nanoGPT` (the conceptual starting point)

`nanoGPT` is a minimal GPT-2 trainer. It is the ancestor of the lineage but is
*not* parameter-, time-, or artifact-budget-aware. The parameter-golf base
script inherits the high-level *shape* of nanoGPT (decoder-only transformer,
cross-entropy LM loss, OWT-style shard streaming) and replaces almost every
internal component.

| Component | nanoGPT |
|---|---|
| `ARCH`  | Pre-norm decoder-only transformer; full multi-head attention (no GQA); learned absolute / sinusoidal pos-emb; LayerNorm; GeLU MLP at 4× expansion; optionally tied embeddings |
| `OPT`   | Single AdamW for **all** parameters |
| `SCHED` | Linear warmup → cosine decay over a fixed step budget |
| `HP`    | GPT-2 124M / 350M shapes; vocab ≈ 50,257 (GPT-2 BPE); seq len 1024 |
| `DATA`  | OpenWebText, GPT-2 BPE tokenizer, packed `.bin` shards |
| `LOOP`  | DDP, `torch.compile`, gradient accumulation, mixed precision |
| `QUANT` | None — fp32/bf16 checkpoints |
| `EVAL`  | Held-out cross-entropy on tokens; no BPB, no compression score |
| `BUDGET`| None — train as long as you want |

---

## Stage 1 — `train_gpt.py` baseline (root of the repo)

This is the script committed at the start of the challenge. Compared to
nanoGPT, almost every box has changed; this is effectively a `modded-nanogpt`
descendant retargeted at a 16 MB / 10-minute artifact constraint.

| Component | Change vs nanoGPT |
|---|---|
| `ARCH`  | **GQA attention** (`num_heads=8`, `num_kv_heads=4`); **RoPE** (`rope_base=10000`); **QK RMSNorm** + learned `q_gain` per head; **relu²** MLP at 2× expansion; per-block learned `attn_scale`, `mlp_scale`, `resid_mix` (mix current hidden with embedding `x0`); **U-Net encoder/decoder skip connections** with learned `skip_weights`; **logit softcap** `tanh(z/30)*30`; tied embeddings on by default. |
| `OPT`   | **Two-optimizer split**: Muon (Newton-Schulz orthogonalized) for 2D matrix params in blocks; Adam for embeddings / scalars / control tensors (`attn_scale`, `mlp_scale`, `resid_mix`, `q_gain`, `skip_weights`). |
| `SCHED` | Wallclock-aware LR warmdown (LRs decay as the time cap approaches); separate `embed_lr`, `head_lr`, `tied_embed_lr`, `matrix_lr`, `scalar_lr`; Muon momentum warmup (`0.85 → 0.95`). |
| `HP`    | `9×512`, `vocab=1024`, `seq_len=1024`, `train_batch_tokens=524 288`, `iterations=20 000`, `mlp_mult=2`. |
| `DATA`  | **FineWeb-10B** with a custom **1024-token SentencePiece BPE** (`fineweb10B_sp1024`); manifest-validated dataset/tokenizer pairing; `.bin` shards. |
| `LOOP`  | `torchrun` DDP across 1–8 GPUs; `grad_accum_steps = 8 / world_size`; `torch.compile`; bf16 autocast. |
| `QUANT` | **Int8 per-row** for 2D tensors, **per-tensor int8** for vectors, **fp32 passthrough** for control tensors matching `CONTROL_TENSOR_NAME_PATTERNS`, fp16 for any other small tensor (≤ 65 536 elements); **zlib level 9** on the int8 stream; final artifact = `train_gpt.py` bytes + `.int8.ptz` bytes. |
| `EVAL`  | **Tokenizer-agnostic bits-per-byte** via SentencePiece token→bytes LUT; full first-50k FineWeb val docs; non-overlapping 1024-token windows. |
| `BUDGET`| `MAX_WALLCLOCK_SECONDS=600` (10 min) hard cap; 16 MB artifact cap (decimal). |

This is what every leaderboard delta below is measured against.

---

## Leaderboard entries

For each entry I list the **affected components** plus a one-line summary of
the actual code/config change. Rank = current public leaderboard rank.

### #1 — `2026-03-18_LongContextSeq2048` (Spokane Way) — `val_bpb 1.2058`

Only environmental config + a few baked-in defaults change; **no architectural
or quantization change**. Result is driven entirely by feeding the same model
twice as many tokens of context per training step and re-tuning the LRs to suit
the bigger effective batch.

| Component | Change |
|---|---|
| `HP`    | `TRAIN_SEQ_LEN: 1024 → 2048` (train *and* eval). Same `TRAIN_BATCH_TOKENS=524 288`, so the per-step micro-batch halves but each token sees up to 2048 tokens of context. |
| `SCHED` | `TIED_EMBED_LR: 0.05 → 0.04`, `MATRIX_LR: 0.04 → 0.032`, `SCALAR_LR: 0.04 → 0.032` (LRs scaled down because effective gradient signal per step changed). |
| `LOOP`  | Step throughput drops to ~52 ms vs ~44 ms baseline (11 564 vs 13 780 steps in the same 600 s wallclock). |
| `EVAL`  | Inherits the longer sequence at val time → more context per token without changing the eval algorithm. |

Untouched: `ARCH`, `OPT`, `DATA`, `QUANT`, `BUDGET`.

### #2 — `2026-03-18_FP16Embed_WD3600` (Renier Velazco) — `val_bpb 1.2197`

A **quantization** fix paired with a **schedule** retune. Identifies that the
tied embedding/LM-head is the most quantization-sensitive tensor in the model.

| Component | Change |
|---|---|
| `QUANT` | **One-line change** in the int8 packer: keep `tok_emb.weight` in fp16 instead of int8. Drops post-quant BPB degradation from ~0.007 → ~0.0005. |
| `HP`    | New env var `MLP_HIDDEN`; default run sets `mlp_hidden = 992` (down from `mlp_mult * dim = 1024`) to claw back the ~500 KB the fp16 embedding now costs in the artifact. |
| `SCHED` | `WARMDOWN_ITERS: 1200 → 3600` (the default schedule was tuned for far more steps than 10 min actually allows); `MATRIX_LR: 0.04 → 0.06`. |
| `LOOP`  | Notes that `NCCL_IB_DISABLE=1` should *not* be set on the eval pod (44 ms/step vs 60 ms/step). Pure config, no code change. |

Untouched: `ARCH` (logical model unchanged, only MLP width tweaked), `OPT`, `DATA`, `EVAL`, `BUDGET`.

### #3 — `2026-03-17_NaiveBaseline` (Baseline) — `val_bpb 1.2244`

Reference snapshot of the root `train_gpt.py` at the start of the challenge.
The diff vs. root is a single docstring tweak — this is "Stage 1" from above
captured into the records folder.

| Component | Change |
|---|---|
| (none) | This *is* the baseline; included so other entries have a fixed comparison point. |

### Non-record — `2026-03-18_Quasi10Bfrom50B_…_4h_pgut3` (Will DePue) — `val_bpb 1.2074`

`diff` against the baseline `train_gpt.py` is **empty**. The entire delta is
the compute budget.

| Component | Change |
|---|---|
| `BUDGET`| `MAX_WALLCLOCK_SECONDS: 600 → 14 400` (4 h) and `ITERATIONS: 20 000 → 500 000`; ~329 k actual steps; ~172 B tokens seen. |
| `EVAL`  | `VAL_LOSS_EVERY: 200 → 20 000` to keep eval cost ≤ 1 % of training time. |

Untouched: `ARCH`, `OPT`, `SCHED`, `HP`, `DATA`, `LOOP`, `QUANT`. Useful as a
data point on what the same recipe delivers when you remove the time budget.

### Pending #1 (claims top of leaderboard) — `2026-03-19_SlidingWindowEval` — `val_bpb 1.1925`

A pure **evaluation** change. The training run is essentially the baseline
(13 450 steps, pre-quant `val_bpb 1.2196` — within noise of `1.2172`). All of
the −0.032 nat improvement comes from how the val set is scored.

| Component | Change |
|---|---|
| `EVAL`  | New `eval_val_sliding(...)` + `forward_logits(...)`: instead of non-overlapping 1024-token chunks (avg ~512 tokens of context per scored token), windows advance by `EVAL_STRIDE=64` and **only the rightmost 64 tokens of each window are scored**, so every token gets ≥ 960 tokens of context. Eval cost goes from ~16 s → ~70 s but stays inside the 10-min eval budget. |
| `LOOP`  | New `EVAL_BATCH_SEQS=1024` to batch sliding windows for GPU utilization. |
| `ARCH`  | *No change in the active path*, but the script also lands dormant scaffolding for two unused experiments — `AttentionLoRA` (per-loop LoRA adapters), depth-recurrence via `NUM_LOOPS`, and QAT (`fake_quantize_int8_per_row` + `_qat` flag in `CastedLinear`). All gated off (`NUM_LOOPS=1 LORA_RANK=0 QAT=0`) for this run. |
| `QUANT` | Inherits baseline int8+zlib (no QAT activated for this submission, despite the scaffolding). |

Untouched in the active path: `OPT`, `SCHED`, `HP`, `DATA`, `BUDGET`.

---

## Component-level matrix

✓ = the entry changed this component vs the challenge baseline (Stage 1).
"·" = unchanged. "○" = code present but disabled in the active run.

| Entry | ARCH | OPT | SCHED | HP | DATA | LOOP | QUANT | EVAL | BUDGET |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Naive Baseline (1.2244)        | ·  | · | · | · | · | · | · | · | · |
| FP16 Embed + WD3600 (1.2197)   | ·  | · | ✓ | ✓ | · | · | ✓ | · | · |
| Long Context Seq2048 (1.2058)  | ·  | · | ✓ | ✓ | · | ✓ | · | (longer ctx) | · |
| Sliding-Window Eval (1.1925)   | ○  | · | · | · | · | ✓ | ○ | ✓ | · |
| 4-h Non-Record (1.2074)        | ·  | · | · | · | · | · | · | (cadence) | ✓ |

Reading the matrix: only **two** boxes have been opened by current public
records — **EVAL** (sliding window) and **QUANT** (fp16 embedding) — and the
single "free" win at the top of the board comes from `EVAL`, which the rules
explicitly allow to be optimized aggressively. The other three deltas are
schedule/HP/budget retunes of an unmodified architecture and optimizer stack.

## What's untouched (i.e. open territory)

Stage 1 introduced a lot of machinery; almost none of it has been re-examined
on the public leaderboard yet:

- `ARCH` — GQA ratio, U-Net skip topology, relu² MLP, RoPE base, logit softcap,
  per-block control scalars, embedding tying are all *exactly* baseline.
- `OPT` — Muon + Adam split has not been re-tuned or replaced; no entry has
  changed momentum, NS-iteration count, or the Adam/Muon parameter partition.
- `DATA` — every public entry uses the canonical `fineweb10B_sp1024` shards
  and the 1024-vocab SP-BPE tokenizer that ships with the repo.
- `QUANT` — only the embedding has been pulled out of int8; per-row int8 +
  zlib for the rest of the model is unchanged. No QAT, no bitnet, no
  alternate compressor (lzma was tried in #2 and lost).
- `LOOP` — DDP / `torch.compile` / grad-accum stack is untouched.

The dormant `NUM_LOOPS` / `AttentionLoRA` / `QAT` scaffolding shipped (but
disabled) inside the sliding-window submission hints at where the next deltas
are likely to come from on the `ARCH` and `QUANT` axes.
