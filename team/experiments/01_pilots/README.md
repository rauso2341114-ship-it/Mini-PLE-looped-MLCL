# 01 · Pilots (round 1 and round 2)

**Question:** before spending ~17 hours on the full run, does looping layers 6–13 lower the loss, is the gain bigger than seed noise, and which variant should go to 3B?

**Setup:** 1,000 steps = 163,840,000 tokens per run (1/18 of the 3B budget), with the same proportions of schedule and data mix as the full run. Each looped run is compared with a control trained with the same seed. One RTX 3090, commit `0c6ac5b`.

## Results (round 2)

Final validation CE at step 1,000 (full vocabulary, frozen `val_l2.bin`). Lower is better.

| Run | K | Step cond. | Seed | Parameters | Final CE | Δ vs same-seed control | tok/s |
|---|---|---|---|---:|---:|---:|---:|
| control | 1 | – | 1337 | 146,496,016 | 3.770014 | – | 78,210 |
| control | 1 | – | 1338 | 146,496,016 | 3.768988 | – | 78,299 |
| looped | 2 | yes | 1337 | 147,168,336 | 3.757443 | **−0.0126** | 43,849 |
| looped | 2 | yes | 1338 | 147,168,336 | 3.759758 | **−0.0092** | 43,999 |
| **looped naive** | 2 | no | 1337 | 146,496,016 | 3.757023 | **−0.0130** | 43,913 |
| looped | 3 | yes | 1337 | 147,840,656 | 3.755140 | **−0.0149** | 34,240 |

Round 1 (seed 1337): control 3.770203, K=2 conditioned 3.756036 (−0.0142). The first K=2 naive run ran out of memory; gradient checkpointing fixed it.

## What we learned

1. **Looping helped on both seeds.** The two controls differ by only 0.0010.
2. **Naive ≈ conditioned** (difference 0.0004): the per-pass modules add 672,320 parameters and no measurable gain.
3. **K=3 adds little:** 0.0023 better than K=2, about the size of the seed-to-seed spread, and 22% slower.
4. **Decision:** the final run uses **K=2 naive**. It has exactly the baseline's parameters, so depth is the only difference.

This is preliminary evidence: few seeds and 164M tokens. The cautions are spelled out in [results/README.md](results/README.md), section 3.

## Files

| File | What it is |
|---|---|
| [RUN.md](RUN.md) | How to run the round-2 pilot |
| [NOTES.md](NOTES.md) | Working notes on this version (Italian) |
| [results/README.md](results/README.md) | Results with corrections to the analysis (Italian) |
| [results/ANALYSIS.md](results/ANALYSIS.md) | Lorenzo's full analysis |
| [results/round2_summary.md](results/round2_summary.md) | Automatic table with CE at every evaluation |
| [results/round2_comparison.png](results/round2_comparison.png) | Validation curves of all six runs |
| `results/pilot_*/` | Raw logs and `metrics.jsonl` of each run |
