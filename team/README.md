# Looped MiniPLE: team folder (Track A)

**Result:** running the middle layers twice lowered the validation loss from **3.0082 to 2.9881 (−0.0202)** with the **same 146,496,016 parameters** and the **same 3B training tokens**. The cost was **1.62×** the training time. The 3B run used a single seed, so the result is preliminary.

Everything outside `team/` is the professor's MiniPLE v1.1.0 plus the code changes listed in [docs/CHANGES_VS_PROFESSOR.md](docs/CHANGES_VS_PROFESSOR.md).

## Where things are

```
team/
├── README.md            this page
├── report/              final report (draft) and result.json
├── slides/              final presentation (.pptx with speaker notes, .pdf)
├── docs/                project guide and the list of changes from the professor's code
└── experiments/         one folder per experiment, in the order we ran them
    ├── 01_pilots/       1,000-step pilots: K=2 vs control, 2 seeds, naive ablation, K=3
    ├── 02_bigram/       hashed-bigram idea: pilot stopped at step 500, dropped
    └── 03_final_3b/     final 3B-token run of K=2 naive, with the evaluation
```

Each experiment folder has the same layout:

| File | What it is |
|---|---|
| `README.md` | Short summary in English: question, result, decision |
| `RUN.md` | Step-by-step instructions to run it on an RTX 3090 |
| `NOTES.md` | Detailed working notes (in Italian) |
| `results/` | Raw logs, `metrics.jsonl`, plots, evaluations and environment |

## Experiments at a glance

| # | Experiment | Tokens | Outcome | Decision |
|---|---|---:|---|---|
| 01 | [Pilots](experiments/01_pilots/README.md) | 164M each | Looping beat the control on both seeds (−0.0126, −0.0092; seed noise 0.0010). Naive ≈ conditioned. K=3 only 0.0023 better and 22% slower | Final candidate: **K=2 naive** |
| 02 | [Bigram](experiments/02_bigram/README.md) | 82M (stopped) | Slightly behind K=2 naive at steps 250 and 500; GPU host lost after step 500 | Dropped |
| 03 | [Final 3B run](experiments/03_final_3b/README.md) | 3.0B | CE 2.9881 vs 3.0082, ahead at 74/74 evaluations; Track B target 4.4% earlier; benchmarks within noise | Main result |

## Other documents

| Document | What it is |
|---|---|
| [report/REPORT.md](report/REPORT.md) | Final report (draft), following `templates/REPORT.md` |
| [report/result.json](report/result.json) | Result metadata, following `templates/result.json` |
| [slides/Final_Presentation.pdf](slides/Final_Presentation.pdf) | Final presentation (18 slides); [.pptx](slides/Final_Presentation.pptx) with speaker notes |
| [../templates/PROPOSAL.md](../templates/PROPOSAL.md) | Experiment proposal, plan change and full experiment ledger |
| [docs/GUIDE_360.md](docs/GUIDE_360.md) | The whole project explained: rules, code, the looping idea, a critical review |
| [docs/CHANGES_VS_PROFESSOR.md](docs/CHANGES_VS_PROFESSOR.md) | Every file we touched and the verified parameter counts |

## Branches

```
professor-v1.1.0   the professor's code, never touched
      |
     main          stable: what we submit; changes arrive only from dev
      |
     dev           everyday work: all new commits go here first
      |
  exp/<name>       one branch per idea that needs new code (e.g. exp/loop-bigram)
```

- **Daily work:** `git checkout dev && git pull`, then commit and `git push`. When dev is ready, bring main up to it so the two stay identical.
- **Variants that are only settings don't need a branch:** K, step conditioning and seed are environment variables of the same code (`LOOP_REPEATS`, `LOOP_STEP_CONDITIONING`, `SEED`).
- **Results** go in the `results/` folder of their experiment: logs, metrics and plots only. Never commit `.pt` checkpoints or `data/`.
- The bigram code stays on `exp/loop-bigram`. Only its documents are copied into `experiments/02_bigram/`.

## Model checkpoint

The final checkpoint `final_l3_mix.pt` (~1.4 GB) is not in Git. Its SHA256 is
`4e55700e0b2d681d1d1560dbe74351ca16aa0d1ab76c726f5b5d008b22354e27`
(all hashes: [experiments/03_final_3b/results/looped_naive_3b/checkpoints.sha256](experiments/03_final_3b/results/looped_naive_3b/checkpoints.sha256)). It goes to the course artifact storage.
