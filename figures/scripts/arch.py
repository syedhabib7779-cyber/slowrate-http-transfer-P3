import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams.update({"font.family": "DejaVu Sans"})
NAVY, BLUE, LIGHT, RED, GREY, GREEN, ORANGE = "#1f4e79", "#5a8fc7", "#dce8f5", "#c0504d", "#6b6b6b", "#3d7a4f", "#e39b3b"


def box(ax, x, y, w, h, txt, fc=LIGHT, ec=NAVY, fs=8.2, bold=False, col="#1a1a1a"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal",
            color=col, linespacing=1.3)


def arr(ax, x1, y1, x2, y2, c=NAVY, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.1, color=c, linestyle=ls))


fig, ax = plt.subplots(figsize=(13.2, 5.6))
ax.set_xlim(0, 1.32); ax.set_ylim(0, 0.56); ax.axis("off")

# input
box(ax, 0.005, 0.20, 0.10, 0.16, "Flow record\n(CICFlowMeter\nfields)", fc="#f4f4f4", ec=GREY)
box(ax, 0.13, 0.20, 0.11, 0.16, "19 features\nEqs. (1)–(4)\nz-score, clip ±20\nEq. (8)", fc="#f4f4f4", ec=GREY)
arr(ax, 0.105, 0.28, 0.13, 0.28, c=GREY)
# groups
gy = [0.40, 0.255, 0.11]
gl = ["Timing shape\n10 features", "Volume shape\n6 features", "Scale\n3 features"]
gc = ["#e8f0f8", "#eef6ee", "#fbf1e4"]
for y, l, c in zip(gy, gl, gc):
    box(ax, 0.275, y, 0.10, 0.07, l, fc=c)
    arr(ax, 0.24, 0.28, 0.275, y + 0.035)
# projections
for y, g, n in zip(gy, ["T", "V", "S"], [10, 6, 3]):
    box(ax, 0.405, y, 0.10, 0.07, f"Linear {n} → 32\n" + r"$h_{%s}=W_{%s}z_{%s}+b_{%s}$" % (g, g, g, g), fs=7.4)
    arr(ax, 0.375, y + 0.035, 0.405, y + 0.035)
# token matrix
box(ax, 0.535, 0.17, 0.08, 0.24, "Token\nmatrix H\n3 × 32\nEq. (9)", fs=7.8)
for y in gy:
    arr(ax, 0.505, y + 0.035, 0.535, 0.29)
# attention
box(ax, 0.64, 0.20, 0.13, 0.18, "Multi-head\nself-attention\n4 heads, d_k = 8\nEq. (10)", fc="#e3ecf7", bold=False)
arr(ax, 0.615, 0.29, 0.64, 0.29)
# residual + LN
box(ax, 0.80, 0.20, 0.11, 0.18, "Dropout 0.3\n+ residual\nLayerNorm\nEq. (11)")
arr(ax, 0.77, 0.29, 0.80, 0.29)
ax.add_patch(FancyArrowPatch((0.572, 0.41), (0.855, 0.38), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                             mutation_scale=10, lw=1.0, color=GREY, linestyle="--"))
ax.text(0.655, 0.415, "residual", fontsize=7.2, color=GREY, ha="center")
# head
box(ax, 0.94, 0.20, 0.12, 0.18, "Flatten (96)\nLinear 96 → 64\nReLU, Dropout\nLinear 64 → 2\nEq. (12)")
arr(ax, 0.91, 0.29, 0.94, 0.29)
box(ax, 1.09, 0.22, 0.10, 0.14, "softmax\nscore s(x)\n= P(attack)", fc="#fbeeee", ec=RED, col="#7a2622")
arr(ax, 1.06, 0.29, 1.09, 0.29)
box(ax, 1.215, 0.22, 0.10, 0.14, "alert if\ns(x) ≥ t_f\nEq. (15)", fc="#fbeeee", ec=RED, col="#7a2622")
arr(ax, 1.19, 0.29, 1.215, 0.29, c=RED)

# training annotations
box(ax, 0.10, 0.005, 0.42, 0.075, "Training only: re-timing augmentation on log_byts_per_s for 50% of each batch,\nk ~ log-uniform[0.3, 3]; approximate Eq. (7) or exact Eq. (6)", fc="#fff8e6", ec=ORANGE, fs=7.4)
arr(ax, 0.28, 0.08, 0.30, 0.11, c=ORANGE, ls="--")
box(ax, 0.60, 0.005, 0.58, 0.075, "Loss: focal loss Eq. (14), α = 0.25, γ = 2; Adam (lr 10⁻³, weight decay 10⁻⁵), batch 256,\n30 epochs, epoch with best validation PR-AUC kept; 11,330 trainable parameters", fc="#fff8e6", ec=ORANGE, fs=7.4)
# MLP comparison
box(ax, 0.60, 0.49, 0.60, 0.05, "Comparison model (MLP, Eq. (13)): 19 → 48 (ReLU, Dropout 0.3) → 32 (ReLU) → 2; 2,594 parameters", fc="#f4f4f4", ec=GREY, fs=7.4)
fig.tight_layout()
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig_arch_fgsan.{e}", dpi=300, bbox_inches="tight")
print("ok")
