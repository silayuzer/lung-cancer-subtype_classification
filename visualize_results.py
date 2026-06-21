import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix

_BASE = Path(__file__).parent.resolve()
PROJECT_DIR = str(_BASE)
OUTPUT_DIR = str(_BASE / "fusion_results")

with open(_BASE / "fusion_results" / "loop_cv_results.json") as f:
    loo = json.load(f)

with open(_BASE / "ablation_results" / "ablation_results.json") as f:
    ablation = json.load(f)

preds = [d["pred"] for d in loo["per_fold"]]
gts   = [d["gt"]   for d in loo["per_fold"]]
cm = confusion_matrix(gts, preds)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["LUAD", "LUSC"],
    yticklabels=["LUAD", "LUSC"],
    linewidths=0.5, linecolor="gray",
    annot_kws={"size": 16, "weight": "bold"},
    ax=ax
)
ax.set_xlabel("Predicted Label", fontsize=13)
ax.set_ylabel("True Label", fontsize=13)
ax.set_title("Confusion Matrix — Cross-Modal Transformer\n(LOO-CV, n=27)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_crossmodal.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved confusion_matrix_crossmodal.png")

models     = list(ablation.keys())
accuracies = [ablation[m]["accuracy"] * 100 for m in models]
f1s        = [ablation[m]["f1_weighted"] * 100 for m in models]
colors     = ["#5B9BD5", "#ED7D31", "#A5A5A5", "#70AD47"]
model_labels = ["CT-only", "WSI-only", "Late-Fusion", "Cross-Modal\n(Proposed)"]

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width/2, accuracies, width, label="Accuracy (%)", color=colors, alpha=0.85, edgecolor="black", linewidth=0.7)
bars2 = ax.bar(x + width/2, f1s,        width, label="F1 Score (%)", color=colors, alpha=0.55, edgecolor="black", linewidth=0.7, hatch="//")

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10)

ax.set_xticks(x)
ax.set_xticklabels(model_labels, fontsize=11)
ax.set_ylim(0, 108)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Ablation Study — NSCLC Subtype Classification (LOO-CV, n=27)", fontsize=12, fontweight="bold")
ax.legend(fontsize=11)
ax.yaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "ablation_chart.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved ablation_chart.png")

per_class_acc = [cm[i,i]/cm[i].sum()*100 for i in range(2)]
sensitivity = cm[1,1] / (cm[1,1] + cm[1,0]) * 100
specificity = cm[0,0] / (cm[0,0] + cm[0,1]) * 100
overall_acc = loo["accuracy"] * 100

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(["LUAD", "LUSC"], per_class_acc, color=["#5B9BD5","#ED7D31"], edgecolor="black", linewidth=0.7, width=0.4)
for i, v in enumerate(per_class_acc):
    axes[0].text(i, v+1, f"{v:.1f}%", ha="center", fontsize=13, fontweight="bold")
axes[0].set_ylim(0, 110)
axes[0].set_ylabel("Accuracy (%)", fontsize=12)
axes[0].set_title("Per-Class Accuracy\nCross-Modal Transformer (ABMIL)", fontsize=12, fontweight="bold")
axes[0].yaxis.grid(True, linestyle="--", alpha=0.6)
axes[0].set_axisbelow(True)

metrics = ["Sensitivity\n(LUSC Recall)", "Specificity\n(LUAD Recall)", "Overall\nAccuracy"]
values  = [sensitivity, specificity, overall_acc]
bar_colors = ["#70AD47", "#5B9BD5", "#ED7D31"]
axes[1].bar(metrics, values, color=bar_colors, edgecolor="black", linewidth=0.7, width=0.4)
for i, v in enumerate(values):
    axes[1].text(i, v+1, f"{v:.1f}%", ha="center", fontsize=13, fontweight="bold")
axes[1].set_ylim(0, 110)
axes[1].set_ylabel("Score (%)", fontsize=12)
axes[1].set_title("Clinical Metrics\nCross-Modal Transformer (ABMIL)", fontsize=12, fontweight="bold")
axes[1].yaxis.grid(True, linestyle="--", alpha=0.6)
axes[1].set_axisbelow(True)

plt.suptitle("Cross-Modal Transformer — LOO-CV Results (n=27 paired patients)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "clinical_metrics.png"), dpi=150, bbox_inches="tight")
plt.close()
print("Saved clinical_metrics.png")
print("\nAll figures saved to fusion_results/")