# -*- coding: utf-8 -*-
"""根据 reports/hparam/ 下的实验结果生成超参数实验图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HP = os.path.join(ROOT, "reports", "hparam")
FIG = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

with open(os.path.join(HP, "lr_search.json"), encoding="utf-8") as f:
    lr_search = json.load(f)
with open(os.path.join(HP, "lr_convergence.json"), encoding="utf-8") as f:
    lr_conv = json.load(f)
with open(os.path.join(HP, "lr_gradient_check.json"), encoding="utf-8") as f:
    lr_check = json.load(f)
with open(os.path.join(HP, "kmeans_summary.json"), encoding="utf-8") as f:
    km_summary = json.load(f)
with open(os.path.join(HP, "kmeans_convergence.json"), encoding="utf-8") as f:
    km_conv = json.load(f)

# 1) 固定 l2=0.001 时不同 lr 的损失曲线
fig, ax = plt.subplots(figsize=(8, 4.8))
for lr in lr_search["grid"]["lr"]:
    key = f"{lr}:0.001"
    if key in lr_conv["histories"]:
        hist = lr_conv["histories"][key]
        ax.plot(range(1, len(hist) + 1), hist, label=f"lr={lr:g}")
ax.set_xlabel("迭代轮数")
ax.set_ylabel("训练损失")
ax.set_title("逻辑回归不同学习率的收敛曲线（l2=0.001）")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hparam_lr_convergence.png"), dpi=150)
plt.close(fig)

# 2) 原代码梯度写法与修正后写法的收敛对比
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(range(1, len(lr_check["fixed"]["history"]) + 1),
        lr_check["fixed"]["history"], label="修正后（按样本平均）")
ax.plot(range(1, len(lr_check["baseline"]["history"]) + 1),
        lr_check["baseline"]["history"], label="原代码写法")
ax.set_yscale("log")
ax.set_xlabel("迭代轮数")
ax.set_ylabel("损失（对数刻度）")
ax.set_title(f"梯度尺度修正前后对比（lr={lr_check['config']['lr']}, l2={lr_check['config']['l2']}）")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hparam_lr_gradient_check.png"), dpi=150)
plt.close(fig)

# 3) 验证集 logloss 热力图
lrs = lr_search["grid"]["lr"]
l2s = lr_search["grid"]["l2"]
mat = np.zeros((len(l2s), len(lrs)))
for r in lr_search["rows"]:
    j = lrs.index(r["lr"])
    i = l2s.index(r["l2"])
    mat[i, j] = r["val_logloss"]
fig, ax = plt.subplots(figsize=(8, 4.8))
im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(lrs)))
ax.set_xticklabels([f"{x:g}" for x in lrs])
ax.set_yticks(range(len(l2s)))
ax.set_yticklabels([f"{x:g}" for x in l2s])
ax.set_xlabel("学习率 lr")
ax.set_ylabel("正则化系数 l2")
ax.set_title("验证集 logloss 网格（越小越好）")
for i in range(len(l2s)):
    for j in range(len(lrs)):
        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="验证集 logloss")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hparam_lr_val_heatmap.png"), dpi=150)
plt.close(fig)

# 4) KMeans 轮廓系数与 inertia 随 k 的变化
summary = km_summary["summary"]
ks = [r["k"] for r in summary]
sil_mean = [r["sil_mean"] for r in summary]
sil_std = [r["sil_std"] for r in summary]
ine_mean = [r["inertia_mean"] for r in summary]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
axes[0].errorbar(ks, sil_mean, yerr=sil_std, marker="o", capsize=4)
axes[0].set_xlabel("簇数 k")
axes[0].set_ylabel("平均轮廓系数")
axes[0].set_title("轮廓系数随 k 的变化")
axes[0].grid(alpha=0.3)
axes[1].plot(ks, ine_mean, marker="o")
axes[1].set_xlabel("簇数 k")
axes[1].set_ylabel("平均 inertia")
axes[1].set_title("inertia 随 k 的变化")
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hparam_kmeans_selection.png"), dpi=150)
plt.close(fig)

# 5) KMeans 迭代收敛曲线
fig, ax = plt.subplots(figsize=(8, 4.8))
for k, trace in km_conv.items():
    ax.plot(range(1, len(trace) + 1), trace, marker="o", markersize=3, label=f"k={k}")
ax.set_xlabel("迭代次数")
ax.set_ylabel("inertia")
ax.set_title("K-Means 迭代过程中的 inertia（seed=42）")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "hparam_kmeans_convergence.png"), dpi=150)
plt.close(fig)

print("saved hyperparameter figures to", FIG)
