"""
Turn results/results.json into the figures and tables used in the report.
Nothing here is typed by hand: every number comes from the JSON.

Run:   python make_figures.py
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

R = json.load(open("results/results.json"))
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "scratch": "Scratch CNN (32px)",
    "vgg16_transfer": "VGG16 transfer",
    "resnet18_transfer": "ResNet18 transfer",
    "vgg16_finetune": "VGG16 fine-tune (lr 1e-3)",
    "resnet18_finetune": "ResNet18 fine-tune (lr 1e-3)",
    "vgg16_finetune_lr1e-4": "VGG16 fine-tune (lr 1e-4)*",
    "resnet18_finetune_lr1e-4": "ResNet18 fine-tune (lr 1e-4)*",
}
ORDER = [k for k in LABELS if k in R]

# 1. sample images
random.seed(1)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.4))
for row, cls in enumerate(["Positive", "Negative"]):
    files = random.sample(sorted(Path("data", cls).glob("*.jpg")), 5)
    for ax, f in zip(axes[row], files):
        ax.imshow(Image.open(f).convert("RGB")); ax.axis("off")
        ax.set_title("crack" if cls == "Positive" else "no crack", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "samples.png", dpi=150); plt.close()

# 2. scratch model: accuracy and loss vs epochs (task c)
h = R["scratch"]["history"]
ep = [x["epoch"] for x in h]
fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
ax1.plot(ep, [x["test_acc"] for x in h], "o-", color="#1f77b4", label="test accuracy")
ax1.set_xlabel("epoch"); ax1.set_ylabel("test accuracy (%)", color="#1f77b4")
ax2 = ax1.twinx()
ax2.plot(ep, [x["loss"] for x in h], "s--", color="#d62728", label="train loss")
ax2.set_ylabel("training loss", color="#d62728")
ax1.set_xticks(ep); ax1.grid(alpha=.3)
plt.title("Scratch CNN: effect of the number of epochs")
plt.tight_layout(); plt.savefig(OUT / "scratch_epochs.png", dpi=150); plt.close()

# 3. bar chart of final test accuracy
fig, ax = plt.subplots(figsize=(7.5, 3.8))
accs = [R[k]["final_test_acc"] for k in ORDER]
bars = ax.barh([LABELS[k] for k in ORDER], accs, color="#4c72b0")
for b, a in zip(bars, accs):
    ax.text(a + 0.1, b.get_y() + b.get_height() / 2, f"{a:.2f}%", va="center", fontsize=8)
ax.set_xlim(min(accs) - 3, 100.8); ax.invert_yaxis(); ax.set_xlabel("test accuracy (%)")
plt.tight_layout(); plt.savefig(OUT / "comparison.png", dpi=150); plt.close()

# 4. loss curves of the pretrained runs
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for k in ORDER[1:]:
    hh = R[k]["history"]
    ax.plot([x["epoch"] for x in hh], [x["loss"] for x in hh], "o-", label=LABELS[k])
ax.set_xlabel("epoch"); ax.set_ylabel("training loss"); ax.set_xticks([1, 2, 3])
ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "pretrained_loss.png", dpi=150); plt.close()

# 5. confusion matrices: scratch vs best
best = max(ORDER, key=lambda k: R[k]["final_test_acc"])
fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
for ax, k in zip(axes, ["scratch", best]):
    cm = R[k]["confusion"]
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=13,
                    color="white" if cm[i][j] > 100 else "black")
    ax.set_xticks([0, 1], ["no crack", "crack"]); ax.set_yticks([0, 1], ["no crack", "crack"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(LABELS[k], fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "confusion.png", dpi=150); plt.close()

# 6. LaTeX tables
def prf(cm):
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return p, r, (2 * p * r / (p + r) if p + r else 0)

rows = []
for k in ORDER:
    x = R[k]; p, r, f1 = prf(x["confusion"])
    rows.append(f"{LABELS[k]} & {x['image_size']} & {x['epochs']} & {x['trainable_params']:,} & "
                f"{x['total_params']:,} & {x['final_test_acc']:.2f} & {p:.3f} & {r:.3f} & {f1:.3f} & "
                f"{x['seconds']:.0f} \\\\")
Path("report/results_table.tex").write_text("\n".join(rows).replace("_", "\\_") + "\n")

ep_rows = [f"{x['epoch']} & {x['loss']:.4f} & {x['test_acc']:.2f} \\\\" for x in h]
Path("report/scratch_table.tex").write_text("\n".join(ep_rows) + "\n")

pre_rows = []
for k in ORDER[1:]:
    cells = " & ".join(f"{x['loss']:.3f} / {x['test_acc']:.2f}" for x in R[k]["history"])
    pre_rows.append(f"{LABELS[k]} & {cells} \\\\")
Path("report/pretrained_table.tex").write_text("\n".join(pre_rows) + "\n")
print("figures and tables written; best run:", best, R[best]["final_test_acc"])
