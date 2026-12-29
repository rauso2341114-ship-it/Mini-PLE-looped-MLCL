"""Plot validation CE vs consumed tokens for the 3B control and the looped run.

Marks the Track B target, the WSD schedule and the data boundaries, and writes
the underlying numbers to a CSV. Run from the repository root:

    python team/experiments/02_final_3b/plot_validation.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parent / "results"
CONTROL = ROOT / "baselines/3b/metrics.jsonl"
LOOPED = RESULTS / "looped_naive_3b/metrics.jsonl"
TARGET = 3.0082439556717873

# Boundaries from the run's start event (metrics.jsonl "args").
WARMUP_END = 10_000_000
MIX_START = 1_500_000_000      # L2 -> L3 mix 75%
DECAY_START = 2_100_000_000    # WSD cooldown, L3 mix 50%, full softmax


def validation(path):
    out = {}
    for line in path.open(encoding="utf8"):
        event = json.loads(line)
        if event.get("event") == "validation":
            out[event["step"]] = (event["tokens"], event["loss"])
    return out


control, looped = validation(CONTROL), validation(LOOPED)
steps = sorted(set(control) & set(looped))
tokens = [control[s][0] for s in steps]
ce_c = [control[s][1] for s in steps]
ce_l = [looped[s][1] for s in steps]
delta = [b - a for a, b in zip(ce_c, ce_l)]
crossing = next(s for s in steps if looped[s][1] <= TARGET)

with (RESULTS / "validation_ce_vs_tokens.csv").open("w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["step", "tokens", "control_k1_ce", "looped_k2_naive_ce", "delta"])
    for row in zip(steps, tokens, ce_c, ce_l, delta):
        w.writerow(row)

x = [t / 1e9 for t in tokens]
TEAL, RED = "#1f7a80", "#b0234f"
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
for ax in (top, bottom):
    ax.axvspan(0, WARMUP_END / 1e9, color="0.85", lw=0)
    ax.axvspan(DECAY_START / 1e9, 3.0, color="#f6eef2", lw=0)
    ax.axvline(MIX_START / 1e9, color="0.5", ls="-.", lw=0.8)
    ax.axvline(DECAY_START / 1e9, color="0.5", ls="-.", lw=0.8)
    ax.grid(alpha=0.3)
top.plot(x, ce_c, color=TEAL, lw=1.6, marker="o", ms=2, label="Control K=1 (supplied), final 3.0082")
top.plot(x, ce_l, color=RED, lw=1.6, marker="o", ms=2, label="Looped K=2 naive, final 2.9881")
top.axhline(TARGET, color="0.3", ls="--", lw=0.9, label="Track B target CE 3.0082")
top.axvline(looped[crossing][0] / 1e9, color=RED, ls=":", lw=0.9)
top.annotate(f"target reached: step {crossing:,}\n{looped[crossing][0] / 1e9:.3f}B tokens, CE {looped[crossing][1]:.4f}",
             xy=(looped[crossing][0] / 1e9, TARGET), xytext=(2.15, 3.33), fontsize=8,
             arrowprops=dict(arrowstyle="->", lw=0.7))
tr = top.get_xaxis_transform()
top.text(0.75, 1.01, "stable LR, L2 data (warmup: first 10M tokens)", transform=tr, fontsize=7.5, color="0.35", ha="center", va="bottom")
top.text(1.8, 1.01, "L3 mix 75%", transform=tr, fontsize=7.5, color="0.35", ha="center", va="bottom")
top.text(2.55, 1.01, "cooldown, L3 mix 50%,\nfull softmax", transform=tr, fontsize=7.5, color="0.35", ha="center", va="bottom")
top.set_ylim(2.95, 3.7)
top.set_ylabel("Full-vocabulary validation CE (nats)")
top.set_title("Frozen val_l2.bin cross-entropy vs consumed tokens (3B budget)", pad=26)
top.legend(loc="lower left", fontsize=8)
bottom.fill_between(x, delta, 0, color="#f3d3de", lw=0)
bottom.plot(x, delta, color=RED, lw=1.2)
bottom.axhline(0, color="0.4", lw=0.7)
bottom.set_ylabel("ΔCE (looped − control)")
bottom.set_xlabel("Consumed training tokens (billions)")
fig.savefig(RESULTS / "validation_ce_vs_tokens.png", dpi=150, bbox_inches="tight")
fig.savefig(RESULTS / "validation_ce_vs_tokens.svg", bbox_inches="tight")
print(f"{len(steps)} evaluations; crossing at step {crossing}; min delta {min(delta):.4f}")
