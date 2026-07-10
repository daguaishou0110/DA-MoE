import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

# Top-conference style: larger font, clean axes
mpl.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Ablation results (from exp17_ablation_*.txt)
configs = [
    "Baseline\nMLP",
    "Attn-only",
    "MoE-only",
    "Full\nDA-MoE",
]

acc = np.array([0.7042, 0.6908, 0.4808, 0.7742])
f1  = np.array([0.6934, 0.6732, 0.3762, 0.7616])
mcc = np.array([0.6694, 0.6530, 0.4322, 0.7473])

x = np.arange(len(configs))
width = 0.25

fig, ax = plt.subplots(figsize=(6, 3.2))

ax.bar(x - width, acc, width, label="ACC",        color="#1f77b4")  # blue
ax.bar(x,         f1,  width, label="F1 (macro)", color="#ff7f0e")  # orange
ax.bar(x + width, mcc, width, label="MCC",        color="#2ca02c")  # green

ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(configs)
ax.set_ylim(0.0, 0.9)
ax.set_title("Ablation of DA-MoE components on Kvasir")

# Clean style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper left", frameon=False)

fig.tight_layout()
fig.savefig("fig_ablation_da_moe.png", bbox_inches="tight")
fig.savefig("fig_ablation_da_moe.pdf", bbox_inches="tight")
plt.close(fig)
