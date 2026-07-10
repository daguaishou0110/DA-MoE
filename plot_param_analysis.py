import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl

mpl.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.0,
})

# Descriptor dimensions
ds = np.array([32, 64, 128])

# ACC values from exp18 param analysis (with (4,64) replaced by full DA-MoE result)
acc_k2 = np.array([0.7217, 0.7225, 0.6508])
acc_k4 = np.array([0.7583, 0.7742, 0.2500])  # K=4, d=64 uses full ablation result
acc_k6 = np.array([0.7375, 0.7358, 0.7158])
acc_k8 = np.array([0.7817, 0.7658, 0.6383])

colors = {
    2: "#1f77b4",  # blue
    4: "#ff7f0e",  # orange
    6: "#2ca02c",  # green
    8: "#d62728",  # red
}

# Accuracy plot
fig, ax = plt.subplots(figsize=(5.5, 3.2))

ax.plot(ds, acc_k2, marker="o", color=colors[2], label="K=2")
ax.plot(ds, acc_k4, marker="s", color=colors[4], label="K=4 (ours)")
ax.plot(ds, acc_k6, marker="^", color=colors[6], label="K=6")
ax.plot(ds, acc_k8, marker="D", color=colors[8], label="K=8")

ax.set_xlabel("Descriptor dimension $d$")
ax.set_ylabel("Accuracy")
ax.set_xticks(ds)
ax.set_ylim(0.2, 0.85)
ax.set_title("Effect of number of experts $K$ and dimension $d$")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower left", frameon=False, ncol=2)

fig.tight_layout()
fig.savefig("fig_param_da_moe_acc.png", bbox_inches="tight")
fig.savefig("fig_param_da_moe_acc.pdf", bbox_inches="tight")
plt.close(fig)

# MCC plot
mcc_k2 = np.array([0.6868, 0.6832, 0.6128])
mcc_k4 = np.array([0.7259, 0.7473, 0.1776])
mcc_k6 = np.array([0.7024, 0.7012, 0.6783])
mcc_k8 = np.array([0.7521, 0.7339, 0.5889])

fig, ax = plt.subplots(figsize=(5.5, 3.2))

ax.plot(ds, mcc_k2, marker="o", color=colors[2], label="K=2")
ax.plot(ds, mcc_k4, marker="s", color=colors[4], label="K=4 (ours)")
ax.plot(ds, mcc_k6, marker="^", color=colors[6], label="K=6")
ax.plot(ds, mcc_k8, marker="D", color=colors[8], label="K=8")

ax.set_xlabel("Descriptor dimension $d$")
ax.set_ylabel("MCC")
ax.set_xticks(ds)
ax.set_ylim(0.15, 0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower left", frameon=False, ncol=2)

fig.tight_layout()
fig.savefig("fig_param_da_moe_mcc.png", bbox_inches="tight")
fig.savefig("fig_param_da_moe_mcc.pdf", bbox_inches="tight")
plt.close(fig)
