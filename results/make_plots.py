"""Draws the figures in results/ from the saved run outputs. Run from the repository root: python results/make_plots.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = "outputs"
BLUE, LIGHT, GRAY, RED, GREEN = "#1f4e79", "#9bb7d4", "#a6a6a6", "#c0504d", "#4f8a5b"
load = lambda p: json.load(open(f"{O}/{p}"))


def val_by_difficulty(pred_csv):
    v = pd.read_csv(f"{O}/data/validation.csv")
    p = pd.read_csv(pred_csv).rename(columns={"answer": "pred"})
    m = v.merge(p, on="id")
    m["ok"] = m["pred"] == m["answer"]
    return {"overall": m["ok"].mean(), **m.groupby("difficulty")["ok"].mean().to_dict()}


def label_bars(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=7)


# 1. Frozen base vs supplied GRPO baseline vs 3a vs final (validation, 300 questions)
r = load("results.json")
models = {
    "Frozen base": r["base"],
    "Supplied GRPO baseline": r["baseline"]["best_val"],
    "3a (SFT + GRPO)": val_by_difficulty(f"{O}/iter3a/val_preds.csv"),
    "Final: Recipe 4 (SFT + GRPO)": val_by_difficulty("final/val_preds.csv"),
}
cols = ["overall", "easy", "medium", "hard"]
colors = [GRAY, LIGHT, GREEN, BLUE]
fig, ax = plt.subplots(figsize=(9, 4.3))
w = 0.2
for i, (name, res) in enumerate(models.items()):
    bars = ax.bar(np.arange(len(cols)) + (i - 1.5) * w, [res[c] for c in cols], w, label=name, color=colors[i])
    label_bars(ax, bars)
ax.set_xticks(np.arange(len(cols)), [c.capitalize() for c in cols])
ax.set_ylim(0, 1.08)
ax.set_ylabel("validation accuracy")
ax.set_title("Validation accuracy by difficulty (300 questions)")
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
plt.tight_layout()
plt.savefig("results/main_comparison.png", dpi=150)
plt.close()

# 2. SFT only vs after GRPO, for three SFT data sources (same SFT and GRPO settings)
runs = {
    "Recipe 4\n(3a-written data)": ("iter4", 2),
    "4c\n(script-written data)": ("iter4c", 6),
    "4d\n(3a-written + script\nwhere 3a had none)": ("iter4d", 5),
}
sft = [load(f"{d}/results.json")["sft_epochs"]["3"]["n_wrong"] for d, _ in runs.values()]
grpo = [g for _, g in runs.values()]  # greedy wrong of the selected checkpoint, final keep-or-reject measurement
fig, ax = plt.subplots(figsize=(7.5, 3.8))
x = np.arange(len(runs))
b1 = ax.bar(x - 0.18, sft, 0.36, label="SFT only (epoch 3)", color=LIGHT)
b2 = ax.bar(x + 0.18, grpo, 0.36, label="after GRPO (selected checkpoint)", color=BLUE)
label_bars(ax, b1, "{:.0f}")
label_bars(ax, b2, "{:.0f}")
ax.set_xticks(x, list(runs))
ax.set_ylabel("greedy wrong answers (of 600)")
ax.set_title("GRPO's contribution by SFT data source (validation + dev)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/grpo_contribution_by_data_source.png", dpi=150)
plt.close()

# 3. Controlled variation: number of SFT epochs (Recipe 4 data, everything else unchanged)
r4 = load("iter4/results.json")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for key, lab, col in [("sft_epochs", "3-epoch schedule", BLUE), ("sft6_epochs", "6-epoch schedule", RED)]:
    ep = sorted(r4[key], key=int)
    ax[0].plot([int(e) for e in ep], [r4[key][e]["n_wrong"] for e in ep], "o-", color=col, label=lab)
    ax[1].plot([int(e) for e in ep], [r4[key][e]["by_template"]["N * N - N"] for e in ep], "o-", color=col, label=lab)
ax[0].set_xlabel("SFT epoch")
ax[0].set_ylabel("greedy wrong answers (of 600)")
ax[0].set_title("SFT: held-out errors")
ax[1].set_xlabel("SFT epoch")
ax[1].set_ylabel("accuracy")
ax[1].set_title("SFT: accuracy on a * b - c")
for a in ax:
    a.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/sft_epochs_ablation.png", dpi=150)
plt.close()

# 4. Final GRPO run: training reward and held-out errors per saved checkpoint
log = r4["grpo"]["reward_log"]
sc = load("iter4/grpo_sft3/scores.json")
st = np.array([e["step"] for e in log])
rw = np.array([e["reward"] for e in log])
k = 10
sm = np.convolve(rw, np.ones(k) / k, mode="valid")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(st, rw, color=LIGHT, lw=1, label="mean reward per step")
ax[0].plot(st[k - 1:], sm, color=BLUE, lw=2, label=f"{k}-step moving average")
ax[0].set_xlabel("GRPO step")
ax[0].set_ylabel("reward (max 1.0)")
ax[0].set_ylim(0.7, 1.02)
ax[0].set_title("Recipe 4 GRPO: training reward")
ax[0].legend(loc="lower right", fontsize=8)
s = sorted(sc, key=int)
ax[1].plot([int(i) for i in s], [sc[i]["n_wrong"] for i in s], "o-", color=BLUE,
           label="greedy wrong of 600 (validation + dev)")
ax[1].axhline(r4["sft_epochs"]["3"]["n_wrong"], ls="--", color="gray", lw=1)
ax[1].text(100, r4["sft_epochs"]["3"]["n_wrong"] + 0.15, "SFT only: 9", fontsize=8, color="gray")
ax[1].axvline(60, ls=":", color=RED)
ax[1].text(62, 7.6, "selected: step 60", fontsize=8, color=RED)
ax[1].set_ylim(0, 10)
ax[1].set_xlabel("GRPO step")
ax[1].set_ylabel("wrong answers")
ax[1].set_title("Recipe 4 GRPO: held-out errors")
ax[1].legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.savefig("results/recipe4_grpo_training.png", dpi=150)
plt.close()
print("wrote results/*.png")
