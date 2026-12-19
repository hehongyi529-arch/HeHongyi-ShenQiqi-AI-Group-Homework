"""3.1 第二部分配图: 冷启动对比、消融阶梯、敏感性、社交距离。

用法: python ml/plot_recommend_cold.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SRC = os.path.join("reports", "recommend_cold")
FIG = os.path.join("reports", "figures")
os.makedirs(FIG, exist_ok=True)

LABEL = {
    "popularity": "Popularity",
    "itemknn": "ItemKNN",
    "mf": "MF",
    "socialmf_baseline": "SocialMF(基线)",
    "socialmf_fixsign": "SocialMF(修符号)",
    "socialmf_fixnorm": "SocialMF(符号+度数归一)",
    "socialmf_fixnorm_a3.6": "SocialMF(归一+alpha重标定)",
    "socialmf_userweight": "SocialMF(+冷用户加权)",
    "socialaug_itemknn": "社交增强 ItemKNN",
    "socialboot_mf": "社交自举 MF",
    "hybrid_socialboot": "混合(热:ItemKNN/冷:自举)",
    "hybrid_coldfusion": "混合(冷:三路融合)",
}


def load(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return json.load(f)


def fig_cold_bar(rows):
    rows = sorted(rows, key=lambda r: r["cold_p@10"])
    names = [LABEL.get(r["model"], r["model"]) for r in rows]
    vals = [r["cold_p@10"] for r in rows]
    errs = [r["cold_p@10_std"] for r in rows]
    colors = ["#c8c8c8"] * len(rows)
    for i, r in enumerate(rows):
        if r["model"] == "socialmf_baseline":
            colors[i] = "#d9534f"
        elif r["model"] == "itemknn":
            colors[i] = "#2f7d32"
        elif r["model"].startswith("socialmf_"):
            colors[i] = "#4c78a8"
        elif r["model"].startswith("hybrid") or r["model"] == "socialboot_mf":
            colors[i] = "#f0a202"
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    bars = ax.barh(names, vals, xerr=errs, color=colors, edgecolor="#444",
                   capsize=3, height=0.62)
    for b, v, e in zip(bars, vals, errs):
        ax.text(v + e + 0.0016, b.get_y() + b.get_height() / 2, f"{v:.4f}",
                va="center", fontsize=9)
    ax.set_xlabel("冷启动 P@10（10 个留出种子的均值，误差棒为标准差）")
    ax.set_title("冷启动 N=20 用户：SocialMF 基线 0.01 的复现与修正")
    ax.set_xlim(0, max(vals) * 1.28)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rec_cold_bar.png"), dpi=160)
    plt.close(fig)


def fig_ablation(rows):
    order = ["socialmf_baseline", "socialmf_fixsign", "socialmf_fixnorm",
             "socialmf_fixnorm_a3.6", "socialmf_userweight", "socialboot_mf"]
    d = {r["model"]: r for r in rows}
    xs = ["基线\n(+=diff)", "修正符号\n(-=diff)", "+度数归一\n(alpha 不变)",
          "+alpha 重标定\n(×6.07)", "+冷用户\n权重×3", "社交自举\n(邻居初始化)"]
    cold = [d[k]["cold_p@10"] for k in order]
    cold_e = [d[k]["cold_p@10_std"] for k in order]
    p10 = [d[k]["p@10"] for k in order]
    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    ax.bar(xs, cold, yerr=cold_e, color="#4c78a8", edgecolor="#333", capsize=3, width=0.55,
           label="冷启动 P@10")
    for i, (v, e) in enumerate(zip(cold, cold_e)):
        ax.text(i, v + e + 0.0012, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylabel("冷启动 P@10")
    ax.set_ylim(0, max(np.array(cold) + np.array(cold_e)) * 1.28)
    ax2 = ax.twinx()
    ax2.plot(range(len(p10)), p10, "o--", color="#d9534f", label="整体 P@10")
    for i, v in enumerate(p10):
        ax2.text(i, v - 0.006, f"{v:.4f}", ha="center", color="#d9534f", fontsize=8.5,
                 bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2))
    ax2.set_ylabel("整体 P@10")
    ax2.set_ylim(min(p10) * 0.86, max(p10) * 1.12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    ax.set_title("逐项消融：每一步改动对冷启动与整体指标的影响")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rec_ablation_ladder.png"), dpi=160)
    plt.close(fig)


def fig_sens(g):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    ax = axes[0]
    xs = [r["alpha"] for r in g["alpha"]]
    ax.plot(xs, [r["cold_p@10"] for r in g["alpha"]], "o-", label="冷启动 P@10")
    ax.plot(xs, [r["p@10"] for r in g["alpha"]], "s--", label="整体 P@10")
    ax.set_xlabel("社交正则强度 alpha")
    ax.set_title("alpha 敏感性（修正版）")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)

    ax = axes[1]
    xs = [r["cold_boost"] for r in g["cold_boost"]]
    ax.plot(xs, [r["cold_p@10"] for r in g["cold_boost"]], "o-", color="#2f7d32",
            label="冷启动 P@10")
    ax.plot(xs, [r["p@10"] for r in g["cold_boost"]], "s--", color="#888",
            label="整体 P@10")
    ax.set_xlabel("冷启动用户社交权重倍数")
    ax.set_title("冷用户加权敏感性")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)

    ax = axes[2]
    xs = [r["beta"] for r in g["beta"]]
    ax.plot(xs, [r["cold_p@10"] for r in g["beta"]], "o-", color="#f0a202",
            label="冷启动 P@10")
    ax.plot(xs, [r["p@10"] for r in g["beta"]], "s--", color="#444",
            label="整体 P@10")
    ax.set_xlabel("社交增强系数 beta")
    ax.set_title("社交增强 ItemKNN 的 beta 敏感性")
    ax.legend(fontsize=8.5)
    ax.grid(linestyle=":", alpha=0.5)
    fig.suptitle("单一种子(42)上的参数敏感性：曲线平滑但绝对差异 < 一个命中", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rec_sensitivity.png"), dpi=160)
    plt.close(fig)


def fig_distance(gc):
    dist = gc["mean_distance_to_social_mean"]
    labels = ["冷启动用户", "热用户"]
    base = [dist["socialmf_baseline"]["cold"], dist["socialmf_baseline"]["warm"]]
    fix = [dist["socialmf_fixnorm"]["cold"], dist["socialmf_fixnorm"]["warm"]]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.bar(x - 0.19, base, 0.36, label="基线实现 (+=diff)", color="#d9534f")
    ax.bar(x + 0.19, fix, 0.36, label="修正实现 (-=diff, 度数归一)", color="#4c78a8")
    for i, (b, f) in enumerate(zip(base, fix)):
        ax.text(i - 0.19, b + 0.03, f"{b:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.19, f + 0.03, f"{f:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("隐向量到社交邻居加权均值的平均欧氏距离")
    ax.set_title("机制证据：基线把用户向量推离邻居，修正后收敛到邻居附近")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rec_social_distance.png"), dpi=160)
    plt.close(fig)


def fig_split_noise(rows):
    order = ["socialmf_baseline", "socialmf_fixnorm", "socialmf_userweight",
             "socialboot_mf", "itemknn"]
    d = {r["model"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    xs = list(range(42, 52))
    for k in order:
        ax.plot(xs, d[k]["cold_per_split"], "o-", ms=4, label=LABEL.get(k, k))
    ax.set_xlabel("留出种子")
    ax.set_ylabel("冷启动 P@10")
    ax.set_title("逐种子波动：一个命中 = 1/200 = 0.005，单次差异需谨慎解读")
    ax.legend(fontsize=8.5, ncol=2)
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rec_cold_per_split.png"), dpi=160)
    plt.close(fig)


def main():
    main_rows = load("exp_recommend_cold.json")["rows"]
    sens = load("sensitivity.json")
    gc = load("grad_check.json")
    fig_cold_bar(main_rows)
    fig_ablation(main_rows)
    fig_sens(sens)
    fig_distance(gc)
    fig_split_noise(main_rows)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
