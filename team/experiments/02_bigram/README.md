# 02 · Hashed-bigram embedding (dropped)

**Question:** does a small hashed table of token pairs (bigrams), added on top of K=2 naive, lower the loss further?

**Design:** a 98,304 × 128 table indexed by a hash of the previous and current token, projected to width 640 and added to the input. Total 159,160,848 parameters (+12.7M), still within the size rule.

**Code:** branch `exp/loop-bigram` only. This folder holds the documents; the code is not in `dev` or `main`.

## What happened

| Model (seed 1337) | Parameters | CE @ step 250 | CE @ step 500 | tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| K=2 naive (round 2) | 146,496,016 | 5.3156 | 4.3497 | 43,913 | 13.96 GiB |
| K=2 naive + bigram | 159,160,848 | 5.3191 (+0.0035) | 4.3536 (+0.0039) | 42,130 | 14.25 GiB |

- **Compile bug:** the bigram's extra matrix shape exceeded `torch.compile`'s cache limit in Muon. Fixed in commit `a6d12ba` by raising the limit to the number of buckets.
- **GPU host lost:** the rented machine's GPU disconnected after step 500, so the pilot never finished.
- **Signal:** in the first half, where bigram statistics should help most, the bigram model was slightly *behind*. A likely reason is overlap with the PLE table (37.7M parameters), which already gives each token its own per-layer embedding.

**Decision:** dropped. We spent the GPU budget on the final 3B run of K=2 naive instead.

## Files

| File | What it is |
|---|---|
| [PILOT_REPORT.md](PILOT_REPORT.md) | GPU session of 5 Dec 2026: bug, disconnection, partial results (Italian) |
| [NOTES.md](NOTES.md) | The idea and how it was implemented in the loop (Italian) |
| [RUN.md](RUN.md) | How to run the bigram pilot (needs branch `exp/loop-bigram`) |
