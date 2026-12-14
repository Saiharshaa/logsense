"""Headline chart: F1 per method on each dataset, plus cost per million log lines."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from logsense import datasets, evaluate

ROWS = [  # (label, file stem, colour)
    ("PCA (unsup.)", "pca · unsupervised (top 1%)", "#9e9e9e"),
    ("Isolation Forest (unsup.)", "iforest · unsupervised (top 1%)", "#9e9e9e"),
    ("Logistic reg. (supervised)", "logreg (supervised) · p >= 0.5", "#616161"),
    ("Haiku zero-shot", "LLM claude-haiku-5-5 zero-shot", "#2e75b6"),
    ("Haiku few-shot", "LLM claude-haiku-5-5 few-shot", "#2e75b6"),
    ("Haiku, calibrated threshold", "LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train", "#1f4e79"),
    ("Haiku + IForest top-5% filter", "LLM hybrid iforest-top5% + claude-haiku-5-5", "#c55a11"),
]
ENS = {
    "HDFS": "ENSEMBLE LLM claude-haiku-5-5 zero-shot OR iforest · unsupervised (top 1%)",
    "BGL": "ENSEMBLE LLM claude-haiku-5-5 zero-shot · threshold calibrated on 1k train"
    " OR iforest · unsupervised (top 1%)",
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
for ax, system in zip(axes, ("HDFS", "BGL"), strict=True):
    sess = {s.id: s for s in datasets.load(Path("data") / f"{system.lower()}_sessions.jsonl")}
    ens_label = "Haiku OR IForest (no labels)" if system == "HDFS" else "Haiku (calibrated) OR IForest"
    rows = ROWS + [(ens_label, ENS[system], "#548235")]
    names, f1s, cols = [], [], []
    for label, stem, c in rows:
        p = Path("results/pred") / system / f"{stem}.jsonl"
        if p.exists():
            m = evaluate.summarize(evaluate.read_preds(p), sess)
            names.append(label)
            f1s.append(m["f1"])
            cols.append(c)
    ax.barh(names[::-1], f1s[::-1], color=cols[::-1])
    for y, v in enumerate(f1s[::-1]):
        ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8)
    ax.set_title(system)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on the later (test) half of the log")
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("results/f1.png", dpi=150)
print("wrote results/f1.png")
