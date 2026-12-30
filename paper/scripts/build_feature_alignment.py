"""Plot the paired post-BN diagnostic from the 288 recorded batch-layer measurements."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


paper = Path(__file__).resolve().parents[1]
output = paper / "figures" / "review_additions" / "feature_alignment_and_separation.pdf"
aggregates = json.loads((paper / "evidence/followup_completed.json").read_text())["feature_means"]
records = pd.read_csv(paper / "evidence/feature_records.csv")
fields = ["corrupted_source_distance", "ccn_distance", "clean_separation",
          "corrupted_source_separation", "ccn_separation"]
layers = ["bn1", "layer2.1.bn1", "layer3.2.bn2"]
settings = [(ds, order) for ds in ("cifar10", "cifar100") for order in ("shuffled", "class_sorted")]
datasets = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}
orders = {"shuffled": "Shuffled", "class_sorted": "Class-sorted"}

grouped = records.groupby(["dataset", "regime", "layer"])
assert len(records) == 288 and len(aggregates) == len(grouped) == 12
means = grouped[fields].mean()
valid_counts = grouped[fields].count()
for row in aggregates:
    key = (row["dataset"], row["regime"], row["layer"])
    assert len(grouped.get_group(key)) == row["batches"] == 24
    for field in fields:
        assert valid_counts.loc[key, field] == row[field + "_valid_batches"]
        np.testing.assert_allclose(means.loc[key, field], row[field], rtol=0, atol=1e-10)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                    "axes.spines.right": False, "pdf.fonttype": 42})
series = [
    ("clean", "#777777", "o", ":", "Source on clean images"),
    ("corrupted_source", "#b45c33", "s", "--", "Source on corrupted images"),
    ("ccn", "#007c83", "o", "-", "CCN on corrupted images"),
]
fig, axes = plt.subplots(2, 4, figsize=(7.95, 4.65), layout="constrained")
for col, setting in enumerate(settings):
    subset = means.loc[setting].loc[layers]
    counts = valid_counts.loc[setting].loc[layers]
    top, bottom = axes[:, col]
    for name, color, marker, style, label in series:
        distance = [0, 0, 0] if name == "clean" else subset[name + "_distance"]
        top.plot(range(3), distance, color=color, marker=marker, ls=style, lw=1.5, ms=3.5)
        bottom.plot(range(3), subset[name + "_separation"], color=color, marker=marker,
                    ls=style, lw=1.5, ms=3.5, label=label)
    ds, order = setting
    top.set_title(datasets[ds] + "\n" + orders[order], fontsize=10)
    top.set_ylim(-.025, .60)
    top.set_yticks([0, .2, .4, .6])
    valid = int(counts["clean_separation"].iloc[0])
    assert (counts[fields[2:]] == valid).all().all()
    bottom.set_title(f"Multiclass batches: {valid}/24", fontsize=8)
    for ax in (top, bottom):
        ax.set_xticks(range(3), ["Early", "Middle", "Late"], fontsize=8.5)
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
    if col == 0:
        top.set_ylabel("Normalized distance\nto clean moments")
        bottom.set_ylabel("Between-class / within-class\nscatter ratio")
fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3,
           frameon=False, columnspacing=1.2, handletextpad=.45, fontsize=8.6)
fig.savefig(output, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
