# Experiment Results Log

All experiments run on 1xH100, 10-min wallclock, ~1,500 steps, 1 training shard.
Baseline: PR #52 (merged SOTA, seq4096 + Muon momentum 0.99 + warmdown 3000)

| Exp | Name | post-quant val_bpb | vs Baseline | Status |
|-----|------|-------------------|-------------|--------|
| 1 | PR #52 Baseline | 1.3481 | — | baseline |
| 2 | Karpathy Init (0.4x MLP) | 1.3549 | +0.007 worse | rejected |
| 3 | AdamW + Weight Decay | 1.3457 | -0.002 better | promising |
| 4 | All Autoresearch Combined | 1.3911 | +0.043 worse | rejected |
| 5 | Safe Autoresearch (embed_lr=0.1) | — | — | killed early (embed_lr too high) |
| 6 | **AdamW + beta1=0.8 + init 0.68x** | **1.3450** | **-0.003 better** | **BEST RESULT** |
| 8 | beta1=0.8 only | 1.3469 | -0.001 noise | no effect |
| 9 | **init 0.68x only** | **1.3453** | **-0.003 better** | **KEY FINDING** |
| 10 | AdamW + beta1=0.8 (no init) | — | — | server expired at step 600 |

---

## Experiment 1: PR #52 Baseline
- **Script**: `pr52_train_gpt.py` (unmodified PR #52)
- **Settings**: seq4096, batch=393K, matrix_lr=0.02, scalar_lr=0.02, embed_lr=0.03, beta1=0.9, warmdown=3000, warmup=20
- **val_bpb @ 1000**: 1.3730
- **val_bpb @ final (step 1517)**: 1.3396
- **post-quant val_bpb**: 1.3481
- **quant gap**: 0.0085
- **artifact size**: 10.886 MB
- **steps**: 1,517 @ 395.62 ms/step

## Experiment 2: Karpathy-style Init (0.4x MLP, uniform Q/K/V)
- **Script**: `pr52_karpathy_init.py`
- **Changes vs baseline**: Q/K/V explicit uniform init (Uniform(-0.0765, 0.0765)), MLP fc 0.4x scale (Uniform(-0.0306, 0.0306))
- **val_bpb @ 1000**: 1.3822 (+0.009 worse)
- **val_bpb @ final (step 1520)**: 1.3470 (+0.007 worse)
- **post-quant val_bpb**: 1.3549 (+0.007 worse)
- **quant gap**: 0.0079
- **artifact size**: 10.981 MB
- **steps**: 1,520 @ 394.84 ms/step
- **Conclusion**: REJECTED. 0.4x MLP scale too conservative — model spent early steps ramping up MLP contributions instead of using them. Outside noise range (>0.003).

## Experiment 3: AdamW + Weight Decay
- **Script**: `pr52_adamw.py`
- **Changes vs baseline**: torch.optim.Adam → torch.optim.AdamW, embed weight_decay=0.001, scalar weight_decay=0.01, lm_head weight_decay=0.001
- **val_bpb @ 1000**: 1.3727 (-0.0003, within noise)
- **val_bpb @ final (step 1525)**: 1.3387 (-0.0009, within noise)
- **post-quant val_bpb**: 1.3457 (-0.0024, suggestive improvement)
- **quant gap**: 0.0070 (vs 0.0085 baseline — 18% smaller)
- **artifact size**: 10.903 MB
- **steps**: 1,525 @ 393.54 ms/step
- **Conclusion**: PROMISING. Training quality identical but quantization gap reduced by 18%. Effect would likely be larger with more steps on 8xH100. Validated by autoresearch data (embedding WD 0.001 helped there too).

## Experiment 4: All Autoresearch Settings Combined
- **Script**: `pr52_autoresearch.py`
- **Changes vs baseline**: beta1=0.8, embed_lr=0.1, scalar_lr=0.5, warmdown=7500 (75%), warmup=1, AdamW (WD 0.001 embed / 0.01 scalar), init scale 0.68x on Q/K/V/MLP fc, x0_lambda=0.05 (resid_mix[1]), final_lr_frac=0.05
- **val_bpb @ 1000**: 1.4133 (+0.040 MUCH worse)
- **val_bpb @ final (step 1521)**: 1.3701 (+0.031 worse)
- **post-quant val_bpb**: 1.3911 (+0.043 worse)
- **quant gap**: 0.0210 (vs 0.0085 baseline — 2.5x larger!)
- **artifact size**: 9.547 MB (1.3 MB smaller — weight decay shrunk weights)
- **steps**: 1,521 @ 394.73 ms/step
- **Conclusion**: REJECTED. scalar_lr=0.5 (25x increase) and 75% warmdown were too aggressive. Massive early loss spike (step 2: 20.5 vs baseline 12.2). Despite smaller artifact, training and quant quality suffered badly. Lesson: autoresearch settings don't transfer directly to this architecture (tied embeddings, no value embeddings).

## Experiment 5: Safe Autoresearch (no scalar_lr change, moderate warmdown)
- **Script**: `pr52_autoresearch_safe.py`
- **Changes vs baseline**: beta1=0.8, embed_lr=0.1, warmdown=4500 (50%), warmup=1, AdamW (WD 0.001/0.01), init scale 0.68x, x0_lambda=0.05, final_lr_frac=0.05. Kept scalar_lr=0.02 (baseline).
- **Early results before kill**:
  - step 2 train_loss: 23.72 (vs baseline 12.17 — embed_lr=0.1 too high for tied embeddings)
  - step 200 train_loss: 3.14 (vs baseline 2.93 — still 0.21 behind)
- **Conclusion**: KILLED EARLY. embed_lr=0.1 still too aggressive with tied embeddings. The same weight serves as both input embedding and output head — large updates destabilize both paths simultaneously.

---

## Key Learnings

1. **Init scale**: 0.4x (nanochat-style) hurts. 0.68x (autoresearch) untested in isolation — was bundled with other changes that hurt.
2. **AdamW with tiny WD**: Promising for quantization. embed WD=0.001, scalar WD=0.01 reduced quant gap by 18%.
3. **High scalar_lr (0.5)**: Destructive. 25x too much for this architecture.
4. **High embed_lr (0.1)**: Too aggressive for tied embeddings. Causes massive early spikes. PR #52's 0.03 or maybe 0.05 is the safe range.
5. **Autoresearch settings don't transfer directly**: Different architecture (untied embeddings, value embeddings) means different optimal hyperparameters.
6. **Warmdown**: Needs more steps to test properly. On 1xH100 (~1,500 steps), aggressive warmdown hurts because LR decays before the model has learned enough.

## Scripts on server (root@65.108.32.133:~/parameter-golf/)

- `pr52_baseline.py` — Experiment 1
- `pr52_karpathy_init.py` — Experiment 2
- `pr52_adamw.py` — Experiment 3
- `pr52_autoresearch.py` — Experiment 4
- `pr52_autoresearch_safe.py` — Experiment 5
- `pr52_adamw_beta_init.py` — Experiment 6
- `pr52_beta_only.py` — Experiment 8
- `pr52_init_only.py` — Experiment 9
- `pr52_adamw_beta.py` — Experiment 10

---

## Experiment 6: AdamW + beta1=0.8 + init 0.68x (BEST RESULT)
- **Script**: `pr52_adamw_beta_init.py`
- **Changes vs baseline**: (1) Adam → AdamW with WD 0.001 embed / 0.01 scalar, (2) beta1 0.9→0.8, (3) init scale 0.68x on Q/K/V/MLP fc weights
- **val_bpb @ 1000**: 1.3715 (-0.0015 better)
- **val_bpb @ final (step 1524)**: 1.3373 (-0.0023 better)
- **post-quant val_bpb**: 1.3450 (-0.0031 better)
- **quant gap**: 0.0077 (vs 0.0085 baseline — 9% smaller)
- **artifact size**: 10.768 MB (-118 KB smaller than baseline)
- **steps**: 1,524 @ 393.93 ms/step
- **Conclusion**: BEST RESULT. Improvement on every metric. At the 0.003 significance threshold. Ablation (Exp 8/9/10) shows init 0.68x is the main contributor.

## Ablation Study (Experiments 8-10)

### Experiment 8: beta1=0.8 only
- **Script**: `pr52_beta_only.py`
- **Changes vs baseline**: beta1 0.9→0.8 only
- **val_bpb @ 1000**: 1.3730 (identical to baseline)
- **post-quant val_bpb**: 1.3469 (-0.001, noise)
- **Conclusion**: NO EFFECT. beta1=0.8 does nothing on its own with PR #52's low LRs.

### Experiment 9: init 0.68x only (KEY FINDING)
- **Script**: `pr52_init_only.py`
- **Changes vs baseline**: multiply Q/K/V/MLP fc weights by 0.68 after default Kaiming init
- **val_bpb @ 1000**: 1.3723 (-0.0007)
- **val_bpb @ final (step 1524)**: 1.3378 (-0.0018)
- **post-quant val_bpb**: 1.3453 (-0.0028)
- **quant gap**: 0.0075 (vs 0.0085 baseline — 12% smaller)
- **artifact size**: 10.814 MB (-72 KB smaller)
- **Conclusion**: KEY FINDING. Init 0.68x alone accounts for nearly all of Exp 6's improvement. Smaller init → smaller weights → better quantization + slightly better training.

### Experiment 10: AdamW + beta1=0.8 (no init)
- **Script**: `pr52_adamw_beta.py`
- **Changes vs baseline**: AdamW (WD 0.001/0.01) + beta1=0.8
- **Partial results** (server expired at step 600):
  - step 200 train_loss: 2.928 (vs baseline 2.934)
  - step 600 train_loss: 2.399 (vs baseline 2.396)
- **Conclusion**: INCOMPLETE but tracking baseline — consistent with Exp 3 (AdamW alone) and Exp 8 (beta1 alone) both being ~noise.

## Ablation Summary

| Change | post-quant val_bpb | Effect |
|--------|-------------------|--------|
| Baseline | 1.3481 | — |
| AdamW only (Exp 3) | 1.3457 | -0.002 (quant gap) |
| beta1=0.8 only (Exp 8) | 1.3469 | -0.001 (noise) |
| **init 0.68x only (Exp 9)** | **1.3453** | **-0.003 (real)** |
| All three (Exp 6) | 1.3450 | -0.003 (init dominates) |

**Conclusion: Init 0.68x is the winning change.** It improves both training quality and quantization. AdamW adds a small quant benefit on top. beta1=0.8 does nothing. The simplest winning recipe is just **init 0.68x** (one change, 4 lines of code).

---

## Next Steps (when we resume)

### Ready to test on 8xH100:
1. **Experiment 6 recipe on 8xH100** — AdamW + beta1=0.8 + init 0.68x on PR #52's seq4096 config. This is our best finding. Expected to show larger improvement with 8,400 steps vs 1,500.

### Untested ideas still on the list:
2. **MLP 3x** — Artifact is only 10.8 MB, we have 5.2 MB of unused 16 MB budget. MLP 3x (hidden 1536) is the proven move from top PRs.
3. **Int6 quantization** — Compresses more than int8, frees even more space for larger models. Every top submission uses it.
4. **Sliding window eval** (stride=64) — Free ~0.03 BPB improvement at eval time. Already validated by merged PRs.
5. **FP16 embedding passthrough** — Skip int8 quantization on tok_emb.weight. Reduces quant gap further.
6. **Combine all of the above** — The nuclear option: our recipe + MLP 3x + int6 + sliding window + fp16 embed.

### Ideas validated by autoresearch but need careful tuning for our architecture:
7. **x0_lambda init 0.05** — Untested in isolation. Was part of failed experiment 4/5.
8. **Warmdown 50-75%** — Needs 8xH100 with more steps to test properly.
9. **final_lr_frac=0.05** — Don't decay LR to zero. Untested in isolation.

### Sources of insight:
- Karpathy's autoresearch 125-experiment log: `exp/H100/mar8` branch on `karpathy/autoresearch`
- Karpathy's nanochat: `karpathy/nanochat` — different architecture but shared optimizer philosophy
- Competition PRs: PR #52 (merged SOTA training), PR #135 (orthogonal init + int6 + MLP3x, val_bpb=1.1539)

## Local files
- All experiment scripts: `/Users/e108575/parameter-golf/experiments/`
- Inference script: `/Users/e108575/parameter-golf/experiments/inference.py`
- This results log: `/Users/e108575/parameter-golf/experiments/RESULTS.md`
