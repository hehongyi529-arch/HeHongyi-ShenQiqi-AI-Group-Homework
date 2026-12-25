# -*- coding: utf-8 -*-
"""根据 reports/perf/bench.json 和 http_bench.json 生成性能对比图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERF = os.path.join(ROOT, "reports", "perf")
FIG = os.path.join(ROOT, "reports", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

with open(os.path.join(PERF, "bench.json"), encoding="utf-8") as f:
    bench = json.load(f)
with open(os.path.join(PERF, "http_bench.json"), encoding="utf-8") as f:
    httpb = json.load(f)

groups = bench["groups"]
names = ["no_cache_single", "cache_single", "no_cache_batch", "cache_batch"]
labels = ["无缓存\n单条解释", "有缓存\n单条解释", "无缓存\n批量解释", "有缓存\n批量解释"]
p50 = [groups[n]["total_ms"]["p50"] for n in names]
p95 = [groups[n]["total_ms"]["p95"] for n in names]

# 1) 四组总耗时 P50/P95
fig, ax = plt.subplots(figsize=(8, 4.8))
x = range(len(names))
b1 = ax.bar([i - 0.18 for i in x], p50, width=0.36, label="P50", color="#9ecae1")
b2 = ax.bar([i + 0.18 for i in x], p95, width=0.36, label="P95", color="#3182bd")
ax.set_yscale("log")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("耗时（毫秒，对数刻度）")
ax.set_title("推荐接口四组配置耗时对比")
ax.legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "perf_group_p95.png"), dpi=150)
plt.close(fig)

# 2) 无缓存时单条与批量解释的四个阶段 P95
phases = ["score", "rank", "explain", "serialize"]
plabels = ["打分", "排序", "解释", "序列化"]
single = [groups["no_cache_single"]["phases_ms"][p]["p95"] for p in phases]
batch = [groups["no_cache_batch"]["phases_ms"][p]["p95"] for p in phases]
fig, ax = plt.subplots(figsize=(8, 4.8))
x = range(len(phases))
b1 = ax.bar([i - 0.18 for i in x], single, width=0.36, label="单条解释", color="#fdae6b")
b2 = ax.bar([i + 0.18 for i in x], batch, width=0.36, label="批量解释", color="#31a354")
ax.set_yscale("log")
ax.set_xticks(list(x))
ax.set_xticklabels(plabels)
ax.set_ylabel("P95 耗时（毫秒，对数刻度）")
ax.set_title("无缓存时各阶段 P95 耗时分解")
ax.legend()
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "perf_breakdown_p95.png"), dpi=150)
plt.close(fig)

# 3) 每次请求的模型调用次数
calls = [groups[n]["llm_calls_per_request"] for n in names]
fig, ax = plt.subplots(figsize=(8, 4.2))
bars = ax.bar(labels, calls, color=["#9e9ac8", "#bcbddc", "#6baed6", "#2171b5"])
ax.set_ylabel("模型调用次数 / 次请求")
ax.set_title("推荐理由生成的模型调用次数")
for bar, val in zip(bars, calls):
    ax.annotate(f"{val:g}", (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points", xytext=(0, 3), ha="center")
ax.set_ylim(0, max(calls) * 1.25 if max(calls) else 1)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "perf_llm_calls.png"), dpi=150)
plt.close(fig)

# 4) HTTP 端到端 P95（未命中/命中）
hmiss = httpb["cache_miss_http_ms"]["p95"]
hhit = httpb["cache_hit_http_ms"]["p95"]
fig, ax = plt.subplots(figsize=(6, 4.2))
bars = ax.bar(["缓存未命中", "缓存命中"], [hmiss, hhit], color=["#fdae6b", "#74c476"])
ax.set_ylabel("P95 耗时（毫秒）")
ax.set_title("HTTP 推荐接口端到端 P95")
for bar, val in zip(bars, [hmiss, hhit]):
    ax.annotate(f"{val:.3f}", (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points", xytext=(0, 3), ha="center")
ax.set_ylim(0, max(hmiss, hhit) * 1.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "perf_http_p95.png"), dpi=150)
plt.close(fig)

print("saved figures to", FIG)
