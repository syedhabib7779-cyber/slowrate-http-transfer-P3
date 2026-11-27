import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans"})
NAVY, BLUE, LIGHT, RED, GREY, GREEN = "#1f4e79", "#5a8fc7", "#dce8f5", "#c0504d", "#6b6b6b", "#3d7a4f"


def box(ax, x, y, w, h, title, lines, fc=LIGHT, ec=NAVY, tsize=9.5, lsize=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=tsize, weight="bold", color=NAVY)
    for i, ln in enumerate(lines):
        ax.text(x + 0.012, y + h - 0.11 - i * 0.052, ln, ha="left", va="top", fontsize=lsize, color="#222222")


def arrow(ax, x1, y1, x2, y2, c=NAVY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, lw=1.3, color=c))


# ---------------- Figure 1: methodology pipeline ----------------
fig, ax = plt.subplots(figsize=(13.5, 6.4))
ax.set_xlim(0, 1.62); ax.set_ylim(0, 1); ax.axis("off")
W, H, Y = 0.215, 0.42, 0.46
xs = [0.01, 0.24, 0.47, 0.70, 0.93, 1.16, 1.39]
specs = [
    ("1  Data", ["CICIDS2017 (corrected)", "CSE-CIC-IDS2018 (corrected)", "CIC-DoS2017", "CICIDS2017 (original)*", "", "*extractor control only"]),
    ("2  Cleaning & labels", ["finite, non-negative rows", "exact-duplicate removal", "Attempted → benign", "floods removed (2017/18)", "exposure ledger per tool", "cleaning audit"]),
    ("3  Features (19)", ["timing shape: 10", "volume shape: 6", "scale: 3", "18 ratios/counts + 1 rate", "z-score after the cap", "(source train), clip ±20"]),
    ("4  Block partition", ["20 file-order blocks / tool", "source: 12 / 4 / 4", "target benign 10 cal / 10 test", "all target attacks → test", "variant: near-duplicate", "  groups kept together"]),
    ("5  Models", ["FGSAN ± re-timing", "  (approx. / exact)", "MLP", "random forest, logistic reg.", "focal loss, 30 epochs", "10 seeds (main)"]),
    ("6  Thresholds", ["benign scores only", "transferred: source", "  validation benign", "target-native: target", "  calibration blocks", "budgets 0.1 / 1 / 5 %"]),
    ("7  Evaluation", ["recall per tool", "realised FPR, counts by seed", "matched-FPR ROC slice", "pAUC (FPR ≤ 1%)", "shared seed × block draws", "paired diffs + Holm"]),
]
for x, (t, ls) in zip(xs, specs):
    box(ax, x, Y, W, H, t, ls)
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, a + W + 0.002, Y + H / 2, b - 0.004, Y + H / 2)
# controls band
ax.add_patch(FancyBboxPatch((0.01, 0.03), 1.595, 0.33, boxstyle="round,pad=0.012,rounding_size=0.02",
                            fc="#fbeeee", ec=RED, lw=1.2))
ax.text(0.80, 0.335, "Controls and alternative explanations tested", ha="center", va="top", fontsize=10, weight="bold", color=RED)
ctrl = [
    ("Same-dataset", "per-tool block CV\n(standard + grouped)\nflow-level random split"),
    ("Tool exposure", "untrained tool (2018→2017)\nLOTO vs native, paired\n(CIC-DoS2017)"),
    ("Source design", "Slowloris only vs both\ntools; 20:1 cap vs\nuncapped"),
    ("Extractor", "corrected → original\n(same packets);\noriginal-extractor source"),
    ("Target benign", "re-standardisation\nquantile mapping\nIsolation Forest, AE"),
    ("Features / model", "group ablations\nrandom-subset null\nFGSAN, MLP, RF, LR"),
    ("Labels / partitions", "Attempted dropped; payload\n≥ 20 B; conflicts; dedup\norder; near-dup overlap"),
]
cw = 1.595 / 7
for i, (t, d) in enumerate(ctrl):
    cx = 0.01 + i * cw
    ax.add_patch(Rectangle((cx + 0.008, 0.06), cw - 0.016, 0.215, fc="white", ec=RED, lw=0.8))
    ax.text(cx + cw / 2, 0.255, t, ha="center", va="top", fontsize=8, weight="bold", color="#7a2622")
    ax.text(cx + cw / 2, 0.205, d, ha="center", va="top", fontsize=7.4, color="#222222", linespacing=1.45)
arrow(ax, 0.80, 0.37, 0.80, Y - 0.01, c=RED)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig1_methodology.{e}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Figure 2: partition and calibration schematic ----------------
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.set_xlim(-3.2, 21.5); ax.set_ylim(-0.6, 6.4); ax.axis("off")
cols = {"train": NAVY, "val": BLUE, "test": "#f0a24a", "cal": GREEN, "ttest": "#f0a24a"}
import numpy as np
rng = np.random.default_rng(42)


def row(y, label, roles):
    ax.text(-0.3, y + 0.35, label, ha="right", va="center", fontsize=8.5)
    for i, r in enumerate(roles):
        ax.add_patch(Rectangle((i, y), 0.92, 0.7, fc=cols[r], ec="white", lw=0.8))


perm = rng.permutation(20)
src_roles = ["train"] * 20
for j, b in enumerate(perm):
    src_roles[b] = "train" if j < 12 else ("val" if j < 16 else "test")
ax.text(10, 6.15, "Source dataset (e.g. CICIDS2017): 20 contiguous file-order blocks per tool label, randomly assigned 12 / 4 / 4",
        ha="center", fontsize=9, weight="bold", color=NAVY)
row(5.0, "benign", src_roles)
perm2 = rng.permutation(20); r2 = ["train"] * 20
for j, b in enumerate(perm2):
    r2[b] = "train" if j < 12 else ("val" if j < 16 else "test")
row(4.1, "Slowloris", r2)
ax.text(10, 3.35, "Target dataset (e.g. CIC-DoS2017): benign blocks split 10 / 10; every attack flow is tested",
        ha="center", fontsize=9, weight="bold", color=NAVY)
perm3 = rng.permutation(20); r3 = ["cal"] * 20
for j, b in enumerate(perm3):
    r3[b] = "cal" if j < 10 else "ttest"
row(2.2, "benign", r3)
row(1.3, "each attack tool", ["ttest"] * 20)
leg = [("source train", "train"), ("source validation → transferred threshold", "val"),
       ("test", "test"), ("target calibration → target-native threshold", "cal")]
for i, (t, k) in enumerate(leg):
    x = -3.0 + i * 6.1
    ax.add_patch(Rectangle((x, 0.05), 0.5, 0.4, fc=cols[k], ec="white"))
    ax.text(x + 0.65, 0.25, t, va="center", fontsize=8)
ax.text(20.5, 5.4, "scaler fitted\non train blocks", fontsize=7.5, va="center", color=GREY)
ax.text(20.5, 2.55, "realised FPR\nmeasured on\ntest blocks", fontsize=7.5, va="center", color=GREY)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig2_partitions.{e}", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------- Graphical abstract ----------------
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.4); ax.axis("off")


def ds(x, y, name, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), 2.3, 1.05, boxstyle="round,pad=0.05,rounding_size=0.15", fc=fc, ec=NAVY, lw=1.3))
    ax.text(x + 1.15, y + 0.68, name, ha="center", fontsize=11, weight="bold", color=NAVY)
    ax.text(x + 1.15, y + 0.3, sub, ha="center", fontsize=8, color="#333")


ds(0.3, 2.9, "CICIDS2017", "corrected · modified extractor", LIGHT)
ds(0.3, 0.6, "CSE-CIC-IDS2018", "corrected · same extractor", LIGHT)
ds(7.4, 1.75, "CIC-DoS2017", "independent benchmark", "#fbeeee")
ax.add_patch(FancyArrowPatch((1.45, 2.85), (1.45, 1.7), arrowstyle="<|-|>", mutation_scale=14, lw=1.6, color=GREEN))
ax.text(1.65, 2.42, "same tool (Slowloris):\n96.8% (2017→2018), 86.8% (reverse)", fontsize=8.5, color=GREEN, va="center", weight="bold")
ax.text(1.65, 1.95, "untrained tool (slowhttptest,\n2018→2017): 25.9%", fontsize=8.5, color="#b07a1d", va="center", weight="bold")
ax.add_patch(FancyArrowPatch((2.65, 3.4), (7.35, 2.45), arrowstyle="-|>", mutation_scale=14, lw=1.6, color=RED))
ax.add_patch(FancyArrowPatch((2.65, 1.1), (7.35, 2.05), arrowstyle="-|>", mutation_scale=14, lw=1.6, color=RED))
ax.text(4.9, 3.15, "13.3% (FGSAN) · 20.3% (MLP)", fontsize=9, color=RED, ha="center", weight="bold", rotation=-11)
ax.text(4.9, 1.0, "0.01% (FGSAN) · 2.0% (MLP)", fontsize=9, color=RED, ha="center", weight="bold", rotation=11)
ax.text(8.55, 1.45, "partial AUC 0.50–0.65\nnative training 87–88%\nheld-out tool 6–73%", fontsize=8, ha="center", va="top", color="#333")
ax.text(5.0, 4.25, "Slowloris recall at a matched 0.09% false-positive rate: transfer between the corrected CIC datasets, not to CIC-DoS2017",
        ha="center", fontsize=10.5, weight="bold", color=NAVY)
ax.text(5.0, 0.25, "Not restored by an original-extractor source, matched source designs, benign alignment, one-class models or grouped partitions",
        ha="center", fontsize=8.3, color=GREY, style="italic")
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/graphical_abstract.{e}", dpi=300, bbox_inches="tight")
plt.close(fig)
print("ok")
