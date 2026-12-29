# 02 · Final 3B-token run: K=2 naive

**Question (Track A):** with the same parameters and the same 2,999,910,400 training tokens, does running layers 6–13 twice give a lower validation CE than the professor's baseline?

**Setup:** K=2 naive, 146,496,016 parameters (identical to the baseline), seed 1337, the professor's 3B recipe unchanged. One RTX 3090, PyTorch 2.8.0 + CUDA 12.8, commit `f427643`. All 6 data SHA256 checks match. Baseline re-scored on the same machine: 3.0082439556717873.

## Results

| | Baseline | Looped K=2 naive | Difference |
|---|---:|---:|---:|
| **Validation CE** (step 18,310) | 3.0082 | **2.9881** | **−0.0202** |
| Perplexity | 20.25 | 19.85 | −2.0% |
| Evaluations below the baseline | – | 74 / 74 | |
| Tokens to reach CE 3.0082 (Track B) | 2.9999B | 2.8672B (step 17,500) | −4.4% |
| Training time | 10.6 h | 17.1 h | 1.62× |
| Average throughput | 80,699 tok/s | 49,481 tok/s | 0.61× |
| Peak GPU memory | 19.25 GiB | 13.94 GiB | 0.72× (of 24 GiB) |

The gap during training: −0.0170 at step 1,000, −0.0164 at step 10,000, −0.0203 at step 16,000, −0.0202 at the end.

**Zero-shot benchmarks** (full test sets, 15,428 examples): no change beyond noise. The ± is the standard error of the difference.

| Task | Metric | Baseline | Looped | Difference |
|---|---|---:|---:|---:|
| HellaSwag | acc_norm | 32.60% | 33.31% | +0.71 ± 0.66 pts |
| PIQA | acc | 64.85% | 64.42% | −0.44 ± 1.58 pts |
| ARC-Easy | acc | 54.63% | 54.38% | −0.25 ± 1.44 pts |
| ARC-Challenge | acc_norm | 26.37% | 24.91% | −1.45 ± 1.77 pts |

## Limits

- **One seed** at 3B: the result is preliminary.
- **Not compute-matched:** 1.62× the training time (Track A fixes tokens, not time). More than the 1.44× extra layers, mostly because of gradient checkpointing.
- **The ablation (naive vs conditioned) exists only at pilot scale.**
- **Benchmarks unchanged:** a −0.02 loss gain is too small to move these scores at 146M parameters.

## Reproduce

```bash
bash scripts/run_3b_experiment.sh
```

It trains the model, scores it and the supplied baseline with the frozen evaluator, and packs the results. Full instructions in [RUN.md](RUN.md) (Italian). The trained checkpoints (`final_l3_mix.pt`, `target_checkpoint.pt`) are in the [`final-checkpoint` release](https://github.com/rauso2341114-ship-it/Mini-PLE-looped-MLCL/releases/tag/final-checkpoint).

## Files

| File | What it is |
|---|---|
| [RUN.md](RUN.md) | Step-by-step instructions for the 3B run (Italian) |
| [NOTES.md](NOTES.md) | Why K=2 naive and what the launcher does, written before the run (Italian) |
| [results/validation_ce_vs_tokens.png](results/validation_ce_vs_tokens.png) · [.csv](results/validation_ce_vs_tokens.csv) | Validation CE vs tokens with target, schedule and data boundaries marked; made by [plot_validation.py](plot_validation.py) |
| [results/comparison_3b.md](results/comparison_3b.md) · [.png](results/comparison_3b.png) | Baseline vs looped table and validation curves (unannotated) |
| [results/looped_naive_3b/](results/looped_naive_3b/) | `metrics.jsonl`, `train.log`, `validation_final.json`, `validation_target.json`, `evaluation.json` (benchmarks), `checkpoints.sha256` |
| [results/reference_3b_validation.json](results/reference_3b_validation.json) | Baseline re-scored on the same machine |
| [results/final_3b_env/](results/final_3b_env/) | GPU, packages, commit and data-hash check |
| [results/final_3b_console.log](results/final_3b_console.log) | Full console output of the run |
