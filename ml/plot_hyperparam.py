# -*- coding: utf-8 -*-
"""3.1-1 超参数实验配图：逻辑回归网格搜索/收敛/梯度对照，K-Means 轮廓系数/收敛。

用法:
  python ml/plot_hyperparam.py                # 全部 5 张
  python ml/plot_hyperparam.py --group lr     # 逻辑回归 3 张
  python ml/plot_hyperparam.py --group kmeans # K-Means 2 张
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "reports", "hparam")
FIG = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return json.load(f)


def fig_lr_search(d):
    rows = d["rows"]
    sel = d["selected"]
    lrs = sorted({r["lr"] for r in rows})
    l2s = sorted({r["l2"] for r in rows})

    def mat(key):
        return np.array([[next(r[key] for r in rows if r["lr"] == lr and r["l2"] == l2)
                          for l2 in l2s] for lr in lrs])

    val, test = mat("val_macro_f1"), mat("test_macro_f1")
    vmin = min(val.min(), test.min())
    vmax = max(val.max(), test.max())
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, M, title in zip(axes, (val, test), ("验证集 Macro-F1", "测试集 Macro-F1")):
        im = ax.imshow(M, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(l2s)))
        ax.set_xticklabels([str(x) for x in l2s])
        ax.set_yticks(range(len(lrs)))
        ax.set_yticklabels([str(x) for x in lrs])
        ax.set_xlabel("L2 正则系数")
        ax.set_ylabel("学习率 lr")
        ax.set_title(title)
        for i in range(len(lrs)):
            for j in range(len(l2s)):
                ax.text(j, i, f"{M[i, j]:.4f}", ha="center", va="center", fontsize=7.5,
                        color="white" if M[i, j] > (vmin + vmax) / 2 else "black")
        si, sj = lrs.index(sel["lr"]), l2s.index(sel["l2"])
        ax.add_patch(plt.Rectangle((sj - 0.5, si - 0.5), 1, 1, fill=False,
                                   edgecolor="#d9534f", lw=2))
        ax.set_xticks(np.arange(-0.5, len(l2s), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(lrs), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
    fig.suptitle("逻辑回归 5×5 网格搜索：验证集与测试集 Macro-F1（红框为验证集选中配置）",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hparam_lr_search.png"), dpi=160)
    plt.close(fig)


def fig_lr_convergence(d, search):
    hist = d["histories"]
    sel = search["selected"]
    sel_key = f"{sel['lr']}:{sel['l2']}"
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    for k, h in hist.items():
        ax.plot(range(1, len(h) + 1), h, color="#9e9e9e", lw=0.7, alpha=0.35)
    ax.plot(range(1, len(hist[sel_key]) + 1), hist[sel_key], color="#d9534f", lw=1.8,
            label=f"选中配置 lr={sel['lr']}, l2={sel['l2']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("训练损失（交叉熵 + L2 项）")
    ax.set_title("逻辑回归 25 组配置的训练损失曲线（灰线为全部配置）")
    ax.legend(fontsize=9)
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hparam_lr_convergence.png"), dpi=160)
    plt.close(fig)


def fig_lr_gradient_check(g):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax = axes[0]
    fd, bd = g["fixed"]["history"], g["baseline"]["history"]
    ax.plot(range(1, len(fd) + 1), fd, color="#2f7d32", lw=1.5, label="修正梯度（除以 n）")
    ax.plot(range(1, len(bd) + 1), bd, color="#d9534f", lw=1.5, label="基线实现（未除以 n）")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("训练损失（对数刻度）")
    ax.set_title(f"同一配置 lr={g['config']['lr']}, l2={g['config']['l2']} 的损失轨迹")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)

    ax = axes[1]
    labels = ["Accuracy", "Macro-F1"]
    fix = [g["fixed"]["val_accuracy"], g["fixed"]["val_macro_f1"]]
    base = [g["baseline"]["val_accuracy"], g["baseline"]["val_macro_f1"]]
    x = np.arange(2)
    w = 0.36
    b1 = ax.bar(x - w / 2, base, w, label="基线实现", color="#d9534f")
    b2 = ax.bar(x + w / 2, fix, w, label="修正梯度", color="#2f7d32")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{b.get_height():.4f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("验证集指标")
    ax.set_title("验证集指标：logloss %.4f → %.4f" % (
        g["baseline"]["val_logloss"], g["fixed"]["val_logloss"]))
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.suptitle("逻辑回归梯度修正前后对照", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hparam_lr_gradient_check.png"), dpi=160)
    plt.close(fig)


def fig_kmeans_silhouette(d):
    sm = d["summary"]
    ks = [r["k"] for r in sm]
    sil = [r["sil_mean"] for r in sm]
    sil_e = [r["sil_std"] for r in sm]
    ine = [r["inertia_mean"] for r in sm]
    ine_e = [r["inertia_std"] for r in sm]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax = axes[0]
    ax.errorbar(ks, sil, yerr=sil_e, fmt="o-", color="#4c78a8", capsize=3,
                label="均值 ± 标准差（10 个种子）")
    for k, s, e in zip(ks, sil, sil_e):
        ax.annotate(f"{s:.4f}", (k, s), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=8)
    ax.axvline(d["best_k"], color="#d9534f", ls=":", lw=1.2)
    ax.set_xlabel("簇数 k")
    ax.set_ylabel("轮廓系数 silhouette")
    ax.set_title(f"轮廓系数（虚线为最优 k={d['best_k']}）")
    ax.grid(linestyle=":", alpha=0.5)

    ax = axes[1]
    ax.errorbar(ks, ine, yerr=ine_e, fmt="s-", color="#f0a202", capsize=3,
                label="均值 ± 标准差（10 个种子）")
    ax.set_xlabel("簇数 k")
    ax.set_ylabel("inertia（簇内平方误差和）")
    ax.set_title("inertia 随 k 增大单调下降")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)
    fig.suptitle("K-Means：6 档 k × 10 个随机种子（用户交互向量按行 L2 归一化）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hparam_kmeans_silhouette.png"), dpi=160)
    plt.close(fig)


def fig_kmeans_convergence(d):
    colors = {"2": "#d9534f", "3": "#4c78a8", "4": "#2f7d32", "5": "#f0a202", "6": "#7b4fa0"}
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for k in ("2", "3", "4", "5", "6"):
        tr = d[k]
        ax.plot(range(1, len(tr) + 1), tr, "o-", ms=3, lw=1.3, label=f"k={k}",
                color=colors[k])
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("inertia（簇内平方误差和）")
    ax.set_title("K-Means 迭代收敛轨迹（seed=42）")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hparam_kmeans_convergence.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("all", "lr", "kmeans"), default="all")
    a = ap.parse_args()
    if a.group in ("all", "lr"):
        search = load("lr_search.json")
        fig_lr_search(search)
        fig_lr_convergence(load("lr_convergence.json"), search)
        fig_lr_gradient_check(load("lr_gradient_check.json"))
    if a.group in ("all", "kmeans"):
        fig_kmeans_silhouette(load("kmeans_summary.json"))
        fig_kmeans_convergence(load("kmeans_convergence.json"))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
