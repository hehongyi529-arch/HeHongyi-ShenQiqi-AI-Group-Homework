"""3.1 第三部分配图: 证据可回溯、坏 JSON 鲁棒性、降级可观测性、结构化齐备率。

用法: python ml/plot_llm_audit.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SRC = os.path.join("reports", "llm_audit")
FIG = os.path.join("reports", "figures")
os.makedirs(FIG, exist_ok=True)

BASE_C = "#9aa0a6"
NEW_C = "#2f6fb5"
WARN_C = "#d1495b"


def load(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved ->", path)


def fig_evidence(res):
    a = res["A_normal_full"]
    metrics = [("evidence_in_text_rate", "证据能在原文回溯"),
               ("evidence_trigger_rate", "证据覆盖触发词"),
               ("evidence_verified_rate", "证据验证通过*")]
    base = [a["baseline"][k] for k, _ in metrics]
    new = [a["patched"][k] for k, _ in metrics]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, base, w, label="基线实现", color=BASE_C)
    b2 = ax.bar(x + w / 2, new, w, label="改造实现", color=NEW_C)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015,
                    f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("比例", fontsize=10)
    ax.set_title("证据质量: 全量 900 条, 同一把尺子度量", fontsize=12, pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    fig.text(0.02, -0.22,
             "* 证据验证 = 非空 + 能在原文回溯 + 覆盖该标签触发词(verify_evidence),"
             " 分母为真实违规数 500",
             fontsize=8, color="#666")
    save(fig, "llm_evidence.png")


def fig_broken(res):
    sw = load("retry_sweep.json")["grid"]
    rate = [g["broken_rate"] * 100 for g in sw]
    base = [g["baseline_accuracy"] for g in sw]
    new = [g["patched_accuracy"] for g in sw]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.plot(rate, base, "o-", color=WARN_C, lw=2, ms=5, label="基线实现(解析失败直接判 normal)")
    ax.plot(rate, new, "s-", color=NEW_C, lw=2, ms=5, label="改造实现(重试 2 次后降级)")
    for i in (0, len(sw) - 1):
        ax.annotate(f"{base[i]:.3f}", (rate[i], base[i]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=9, color=WARN_C)
        ax.annotate(f"{new[i]:.3f}", (rate[i], new[i]), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9, color=NEW_C)
    ax.set_xlabel("注入非法 JSON 的比例 (%)", fontsize=10)
    ax.set_ylabel("准确率", fontsize=10)
    ax.set_title("解析失败鲁棒性: 200 条样本, 种子 2026", fontsize=12)
    ax.set_ylim(0.6, 0.87)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    save(fig, "llm_broken_json.png")


def fig_degraded(res):
    c = res["C_offline_200"]
    b = res["B_broken_json_200"]
    scenes = ["后端不可达\n(200 条)", "20% 坏 JSON\n(200 条)"]
    base_deg = [c["baseline"]["degraded_marked_rate"], b["baseline"]["degraded_marked_rate"]]
    new_deg = [c["patched"]["degraded_marked_rate"], b["patched"]["degraded_marked_rate"]]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    x = np.arange(len(scenes))
    w = 0.32
    b1 = ax.bar(x - w / 2, base_deg, w, label="基线实现(无 degraded 字段)", color=BASE_C)
    b2 = ax.bar(x + w / 2, new_deg, w, label="改造实现", color=NEW_C)
    ax.scatter(x - w / 2, [0.012] * len(x), marker="x", s=70, color=BASE_C, zorder=5)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.02,
                    f"{r.get_height() * 100:.0f}%", ha="center", va="bottom", fontsize=9)
    # 坏 JSON 场景改造侧为 0%，是因为重试已把故障吸收，并非没有降级能力，明确标注避免误读
    ax.annotate("重试已吸收\n未触发降级", (1 + w / 2, 0.06), ha="center", va="bottom",
                fontsize=8.5, color=NEW_C)
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, fontsize=10)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("降级可观测率", fontsize=10)
    ax.set_title("降级是否可被外部观测 (degraded 字段)", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.set_axisbelow(True)
    save(fig, "llm_degraded.png")


def fig_schema(res):
    a = res["A_normal_full"]
    b = res["B_broken_json_200"]
    names = ["A 正常", "B 坏JSON"]
    base = [a["baseline"]["schema_complete_rate"], b["baseline"]["schema_complete_rate"]]
    new = [a["patched"]["schema_complete_rate"], b["patched"]["schema_complete_rate"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0),
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(names))
    w = 0.32
    b1 = ax1.bar(x - w / 2, base, w, label="基线实现(3 字段)", color=BASE_C)
    b2 = ax1.bar(x + w / 2, new, w, label="改造实现(9 字段)", color=NEW_C)
    for bars in (b1, b2):
        for r in bars:
            ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.015,
                     f"{r.get_height() * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=10)
    ax1.set_xlim(-0.55, 1.55)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("结构化字段齐备率", fontsize=10)
    ax1.set_title("输出契约完整性 (schema 1.0 的 9 个字段)", fontsize=11)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center",
               bbox_to_anchor=(0.5, -0.10), ncol=1)
    ax1.grid(axis="y", ls=":", alpha=0.5)
    ax1.set_axisbelow(True)

    sw = load("retry_sweep.json")["grid"]
    rate = [g["broken_rate"] * 100 for g in sw]
    retries = [g["patched_retries"] for g in sw]
    ax2.plot(rate, retries, "^-", color=NEW_C, lw=2, ms=5)
    for i in range(0, len(sw), 2):
        ax2.annotate(str(retries[i]), (rate[i], retries[i]), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8.5, color=NEW_C)
    ax2.set_xlabel("注入非法 JSON 比例 (%)", fontsize=10)
    ax2.set_ylabel("触发重试次数", fontsize=10)
    ax2.set_title("重试链路实际生效", fontsize=11)
    ax2.grid(ls=":", alpha=0.5)
    ax2.set_axisbelow(True)
    save(fig, "llm_schema_retry.png")


def main():
    res = load("exp_llm_audit.json")
    fig_evidence(res)
    fig_broken(res)
    fig_degraded(res)
    fig_schema(res)
    print("done ->", FIG)


if __name__ == "__main__":
    main()