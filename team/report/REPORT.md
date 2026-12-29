# Looped MiniPLE: Recursive Depth Without Additional Parameters

> **Main report:** [Looped-MiniPLE-Report-MLCL.pdf](Looped-MiniPLE-Report-MLCL.pdf) (course CVPR template, 2 pages + references). This page is the long version, following `templates/REPORT.md`, with the full artifact index, hashes and commands that do not fit in the PDF.

Team MLCL: Matteo Angeloro, Lorenzo Maria Amoruso, Carmine Rauso, Lorenzo Valenti · Sapienza Università di Roma · December 2026

## Question and claim

- **Track:** A, lower validation loss at an equal token budget. Track B (tokens to reach the baseline's CE) is reported as a secondary result from the same run.
- **Starting condition:** random initialization, seed 1337, no inherited training tokens.
- **Hypothesis:** running MiniPLE's middle blocks 6–13 twice with the same weights gives each token 26 layers of computation instead of 18, at the same parameter count, and lowers the held-out cross-entropy. We predicted a gain of 0.015–0.045 nats and set success at ≥ 0.01 nats below the control.
- **Why Track A:** the challenge fixes both the parameter count (shared weights counted once) and the token budget, which is exactly where looping adds depth for free. We did not pick Track C, because looping trades speed for quality, nor Tracks D–F, which change the data or adapt a pretrained model.
- **Claim:** at 2,999,910,400 tokens, K=2 naive Looped MiniPLE reaches a validation CE of **2.9881 vs 3.0082** for the supplied baseline (**−0.0202**, perplexity 20.25 → 19.85), with exactly the same 146,496,016 parameters, inside the predicted range and twice the success threshold. It is below the baseline at all 74 scheduled evaluations. **The primary target was met.** The 3B result comes from a single seed and is preliminary.

## Method

**The change.** The 18 blocks of MiniPLE are split into a prelude (blocks 0–5, run once), a core (blocks 6–13, run K times with the same weights) and a coda (blocks 14–17, run once). With K=2 every token goes through 6 + 8×2 + 4 = 26 blocks. A shared weight counts once under the size rule, so the parameter count does not change.

- **Why the middle:** the middle layers of a trained transformer behave most alike, so one can stand in for the next (Sun et al., 2025). Early and late layers are specialised. Blocks 6–13 are exactly two `LLLG` attention motifs (local, local, local, global), so the loop keeps the local/global rhythm.
- **Naive vs step-conditioned:** the naive loop repeats the core unchanged. The step-conditioned version adds per-pass RMSNorms, attention sinks and a PLE gate (+672,320 parameters) so the model can tell the passes apart. The pilots showed no difference, so the final run uses the naive loop.
- **Memory:** gradient checkpointing (Chen et al., 2016) is on by default for K > 1. Without it the first K=2 pilot ran out of memory.
- **Inference:** the KV cache gets one slot per block application (26 for K=2), because the hidden states differ between passes.

**Control.** The instructor's supplied v1.1.0 3B baseline (`baselines/3b`, checkpoint SHA256 `c548e59d…905a`). We use it as a supplied control, not as a run we performed. Parity: all 6 data SHA256 checks of our downloaded corpus match `baselines/3b/data.sha256`. To remove evaluation differences we re-scored the baseline checkpoint on our machine with the same evaluator and settings, and got exactly 3.0082439556717873.

**Held fixed:** corpus bytes, tokenizer, validation file, seed 1337, effective batch 163,840 tokens (20 × 2,048 × 4), MuonAdamW (Muon 8e-4, AdamW 6e-4, weight decay 0.1), the WSD schedule (warmup 62 steps, stable until step 12,817, linear cooldown to step 18,310), the three-stage data curriculum, the sampled-softmax schedule, and all block dimensions.

**Parameter inventory:** 146,496,016 total = trainable = active per token, 0 auxiliary, identical to the control. Variants tested in pilots: step-conditioned K=2 147,168,336; step-conditioned K=3 147,840,656. Both are within the allowed 131.8M–161.1M range.

**Evaluation:** full-vocabulary next-token CE in nats on the first 128 × 2,048 = 262,144 targets of the frozen `val_l2.bin`, with `scripts/evaluate_loss.py` (batch size 20). Scheduled validation every 250 steps. Zero-shot HellaSwag (acc_norm), PIQA (acc), ARC-Easy (acc) and ARC-Challenge (acc_norm) on the full test sets with `scripts/evaluate.py`.

## Reproduction

```bash
bash scripts/install.sh
bash scripts/run_3b_experiment.sh      # CANDIDATE=naive is the default
```

The launcher downloads and checks the data, trains `runs/looped_naive_3b`, scores the final and target checkpoints, downloads and re-scores the supplied baseline, saves checkpoint hashes and the environment, and packs the results without `.pt` files. Step-by-step instructions: `team/experiments/02_final_3b/RUN.md`.

**Loading and using the checkpoint.** Download `final_l3_mix.pt` from the [`final-checkpoint` release](https://github.com/rauso2341114-ship-it/Mini-PLE-looped-MLCL/releases/tag/final-checkpoint) into `runs/looped_naive_3b/` (for example `curl -L -o runs/looped_naive_3b/final_l3_mix.pt https://github.com/rauso2341114-ship-it/Mini-PLE-looped-MLCL/releases/download/final-checkpoint/final_l3_mix.pt`) and check it with `sha256sum runs/looped_naive_3b/final_l3_mix.pt` (expected `4e55700e0b2d681d1d1560dbe74351ca16aa0d1ab76c726f5b5d008b22354e27`). The checkpoint stores its own `model_config` (including the loop settings), so the standard scripts load it with no extra flags:

```bash
# Frozen validation loss (expected 2.9880669489502907)
python scripts/evaluate_loss.py --checkpoint runs/looped_naive_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 --out validation_final.json
# Zero-shot benchmarks (full sets, no --limit)
python -m pip install -r requirements-eval.txt
python scripts/evaluate.py --checkpoint runs/looped_naive_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 --out evaluation.json
# Text generation with the KV cache (fixed seed 1337; greedy with --temperature 0)
python scripts/generate.py --checkpoint runs/looped_naive_3b/final_l3_mix.pt \
  --data-dir baselines/validation --prompt "The capital of Italy is" --temperature 0 --max-new-tokens 64
```

In Python: `state = torch.load(path, map_location="cpu", weights_only=False)`, `cfg = MiniPLEConfig.from_checkpoint(state["model_config"])`, `model = MiniPLE(cfg)`, `model.load_state_dict(state["model"], strict=True)` (as in `scripts/evaluate_loss.py`).

- **Source:** commit `f427643` (recorded in `results/final_3b_env/git-head.txt`).
- **Environment:** 1× RTX 3090 24 GB, PyTorch 2.8.0 + CUDA 12.8, bf16, FlashAttention-2, Liger CE. Package list in `results/final_3b_env/pip-freeze.txt`.
- **Data:** tokenizer SHA256 `78025606…2104272`, validation SHA256 `cd9b0e5c…eb604e81a8`.
- **Correctness checks:** `tests/test_looped_model.py` checks the exact parameter counts and causal masking across passes (changing future tokens leaves earlier logits unchanged). It also checks optimizer coverage, the equivalence of gradient checkpointing, the KV cache and checkpoint round-trips. K=1 reproduces the original model bit for bit, and resuming from a checkpoint is bit-identical. `scripts/check_starter.py` passes.

## Results

| Configuration | Total / trainable params | Consumed tokens | Fixed CE | Target reached? | Time to target | GPU-hours | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Control (supplied baseline) | 146,496,016 / 146,496,016 | 2,999,910,400 | 3.0082 | – (defines it) | – | 10.6 (supplied) | 19.25 GiB |
| Candidate: K=2 naive | 146,496,016 / 146,496,016 | 2,999,910,400 | **2.9881** | Yes, step 17,500 | 16.3 h | 17.1 | 13.94 GiB |
| Ablation: K=2 step-conditioned | 147,168,336 / 147,168,336 | 163,840,000 (pilot only) | 3.7574 at pilot end | – | – | 1.23 | 4.95 GiB |

**Track B.** The previous evaluation before the crossing was at step 17,250 (2,826,240,000 tokens) with CE 3.0120. The crossing came at step 17,500 (2,867,200,000 tokens) with CE 3.0050 ≤ 3.0082, so the target was reached with **4.4% fewer tokens**. The crossing was confirmed by re-scoring the saved `target_checkpoint.pt` with the frozen evaluator. The time to target is 16.3 h, while the baseline needs 10.6 h for the whole run, so in time the looped model is slower. The 10.6 h is the supplied complete-run time, measured on another host (same GPU model and PyTorch 2.8.0+cu128, but driver 580.105.08 and a 390 W power limit, vs our 595.112.07 and 430 W), so the time comparison is only indicative.

After the first 1,000 steps the gap stays between −0.012 and −0.020 nats and grows during the cooldown, ending larger than in the pilots (−0.0130). It is negative at all 74 evaluations (Figure 1 in the PDF).

**The gap during training:**

| Step | Tokens | Baseline | Looped | Δ |
|---:|---:|---:|---:|---:|
| 1,000 | 0.16B | 3.8724 | 3.8553 | −0.0170 |
| 10,000 | 1.64B | 3.2516 | 3.2351 | −0.0164 |
| 16,000 | 2.62B | 3.0711 | 3.0509 | −0.0203 |
| 18,310 | 3.00B | 3.0082 | 2.9881 | −0.0202 |

**Pilots (1,000 steps, 163,840,000 tokens each).** Δ is against the control with the same seed.

| Run | Seed | Final CE | Δ |
|---|---|---:|---:|
| Control K=1 | 1337 / 1338 | 3.770014 / 3.768988 | – |
| K=2 step-conditioned | 1337 / 1338 | 3.757443 / 3.759758 | −0.0126 / −0.0092 |
| K=2 naive | 1337 | 3.757023 | −0.0130 |
| K=3 step-conditioned | 1337 | 3.755140 | −0.0149 |

**Zero-shot benchmarks:**

Full test sets, 15,428 examples, no `--limit`. The ± is the standard error of the difference.

| Task | Metric | Baseline | Looped | Difference |
|---|---|---:|---:|---:|
| HellaSwag | acc_norm | 32.60% | 33.31% | +0.71 ± 0.66 pts |
| PIQA | acc | 64.85% | 64.42% | −0.44 ± 1.58 pts |
| ARC-Easy | acc | 54.63% | 54.38% | −0.25 ± 1.44 pts |
| ARC-Challenge | acc_norm | 26.37% | 24.91% | −1.45 ± 1.77 pts |

Plots: `team/experiments/02_final_3b/results/validation_ce_vs_tokens.png` (validation CE vs consumed tokens for both models, with the target, the WSD schedule and the data boundaries marked; data in `validation_ce_vs_tokens.csv`, script `team/experiments/02_final_3b/plot_validation.py`), `comparison_3b.png` (same curves, unannotated) and `results/looped_naive_3b/losses.png` (training objectives). The raw data is in the `metrics.jsonl` files.

## Interpretation

- **The ablation:** in the pilots, the naive and step-conditioned loops were indistinguishable (difference 0.0004). The gain therefore comes from the extra depth, not from the per-pass modules. This is shown at pilot scale with one seed for the naive loop.
- **Size of the effect:** in the pilots, the loop gained 0.009–0.013, while the two controls differed by 0.0010 at the end. The looped runs on different seeds also differed by 0.0023, and at earlier evaluations the spread was larger (up to 0.0056). We therefore say the effect is larger than the noise we measured, without quoting a precise multiple. At 3B the gap (−0.0202) is larger than in the pilots and stays negative at every evaluation, but only one seed was run.
- **Other explanations:** data, batch, schedule, precision and evaluator are identical. The control was re-scored on the same machine, so a measurement change cannot explain the gap. Hyperparameters were not re-tuned for the looped model, which if anything works against it.
- **Benchmarks:** every difference is within about one standard error. A −0.02 loss gain is too small to move these scores at 146M parameters, and ARC-Challenge is near chance (25% with four choices).
- **Failures:**
  - K=3 gained only 0.0023 nats over step-conditioned K=2 (0.0019 over naive K=2), at 22% lower throughput.
  - A hashed-bigram extension (159,160,848 parameters) hit `torch.compile`'s cache limit in Muon (fixed by raising the limit). Its pilot then stopped after step 500, when the GPU host disconnected; it was 0.0035–0.0039 nats behind K=2 naive at steps 250 and 500, so we dropped it.
  - Problems we hit along the way:
    - the first K=2 pilot ran out of memory, fixed with gradient checkpointing;
    - a launcher crash before step 1,000 could not restart, fixed with restart logic and a lock.

## Cost and limitations

- **GPU-hours (training runs, all attempts):**
  - round-1 pilots ≈ 1.75 h;
  - round-2 pilots 6.35 h;
  - bigram pilot 0.64 h;
  - final run 17.1 h;
  - **total ≈ 25.8 GPU-hours** on RTX 3090.

  Evaluation and setup time are not included. The final run completed without restarts.
- **Not compute-matched:** the looped model ran 26 layers per token instead of 18 (1.44×). Throughput dropped from 80,699 to 49,481 tok/s, and training took 1.62× longer (17.1 h vs 10.6 h). The extra beyond 1.44× is mostly gradient checkpointing. Track A fixes tokens, not time.
- **Single seed at 3B:** the main claim is preliminary.
- **Ablation only at pilot scale.**
- **Development set only:** all CE claims are on the frozen validation set, which also guided the pilot decisions, not an instructor-held-out test set.
- **Inference cost:** 26 KV-cache slots instead of 18, so cache size and per-token latency grow by about 1.44×.
- **Next experiment:** a second 3B seed of K=2 naive would resolve the largest uncertainty. After that: naive vs conditioned at 3B, and a comparison at equal GPU hours.

## Artifact index and references

| Artifact | Location |
|---|---|
| Final checkpoint `final_l3_mix.pt` | [GitHub release `final-checkpoint`](https://github.com/rauso2341114-ship-it/Mini-PLE-looped-MLCL/releases/tag/final-checkpoint); SHA256 `4e55700e0b2d681d1d1560dbe74351ca16aa0d1ab76c726f5b5d008b22354e27` |
| Target checkpoint `target_checkpoint.pt` (step 17,500) | [GitHub release `final-checkpoint`](https://github.com/rauso2341114-ship-it/Mini-PLE-looped-MLCL/releases/tag/final-checkpoint); SHA256 `5873d40c76194ef745f63e96d59feecf8d2138abfab260ad3c76ed823cd20d04` |
| Metrics, logs, evaluations, environment | `team/experiments/02_final_3b/results/` |
| Pilot evidence | `team/experiments/01_pilots/results/` |
| Experiment ledger | `templates/PROPOSAL.md` |
| Result metadata | `team/report/result.json` |
| Report (PDF) | `team/report/Looped-MiniPLE-Report-MLCL.pdf` |
| Slides | `team/slides/` |

**References**

1. J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, S. Sanghai (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023, pp. 4895–4901
2. S. Bae, A. Fisch, H. Harutyunyan, Z. Ji, S. Kim, T. Schuster (2024). *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA.* arXiv:2410.20672
3. T. Chen, B. Xu, C. Zhang, C. Guestrin (2016). *Training Deep Nets with Sublinear Memory Cost.* arXiv:1604.06174
4. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser (2019). *Universal Transformers.* ICLR 2019
5. J. Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* arXiv:2502.05171
6. S. Hu et al. (2024). *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* COLM 2024
7. K. Jordan et al. (2024). *Muon: An Optimizer for Hidden Layers in Neural Networks.* https://kellerjordan.github.io/posts/muon/
8. N. Saunshi, N. Dikkala, Z. Li, S. Kumar, S. J. Reddi (2025). *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025
9. Q. Sun, M. Pickett, A. K. Nain, L. Jones (2025). *Transformer Layers as Painters.* AAAI 2025

Code: the professor's MiniPLE v1.1.0 (tag `professor-v1.1.0`) and our changes, listed in `team/docs/CHANGES_VS_PROFESSOR.md`.
