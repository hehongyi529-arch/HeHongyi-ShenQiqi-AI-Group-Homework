# -*- coding: utf-8 -*-
"""推荐接口性能基准测试。

在项目根目录运行：
    python ml/bench_recommend.py --n 250 --k 10 --seed 42
结果写入 reports/perf/bench.json 和 reports/perf/breakdown.csv。
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import main as M  # noqa: E402


def pct(values, q):
    vals = sorted(values)
    if not vals:
        return 0.0
    k = min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))
    return vals[k]


def summary(values):
    return {
        "mean": round(statistics.mean(values), 4),
        "p50": round(pct(values, 0.50), 4),
        "p95": round(pct(values, 0.95), 4),
        "p99": round(pct(values, 0.99), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def candidate_users(limit=50):
    counts = (M.R > 0).sum(axis=1)
    return [f"u{i + 1:04d}" for i, c in enumerate(counts) if c <= limit]


def run_group(name, users, n, k, use_cache, use_batch, use_score_cache, warmup=False):
    M.ENGINE["cache"].clear()
    # 预热：缓存组先填一次，确保后续测到的是命中路径
    if warmup:
        uid = users[0]
        M._recommend_response(uid, k, use_cache=use_cache, use_batch=use_batch,
                              use_score_cache=use_score_cache)

    calls_before = M.ENGINE["llm"].calls
    totals, phases = [], {"score": [], "rank": [], "explain": [], "serialize": []}
    for idx in range(n):
        uid = users[idx % len(users)]
        t0 = time.perf_counter()
        _, _, timings = M._recommend_response(uid, k, use_cache=use_cache,
                                              use_batch=use_batch,
                                              use_score_cache=use_score_cache)
        t1 = time.perf_counter()
        totals.append((t1 - t0) * 1000.0)
        for key in phases:
            phases[key].append(timings[key] * 1000.0)
    calls = M.ENGINE["llm"].calls - calls_before
    return {
        "requests": n,
        "k": k,
        "cache": use_cache,
        "batch": use_batch,
        "score_cache": use_score_cache,
        "users": len(users),
        "total_ms": summary(totals),
        "phases_ms": {key: summary(vals) for key, vals in phases.items()},
        "llm_calls": calls,
        "llm_calls_per_request": round(calls / n, 4),
        "cache_stats": M.ENGINE["cache"].stats(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "perf"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 导入模块后手动执行启动预热
    M._warm()
    rng = random.Random(args.seed)
    users = candidate_users()
    sample_users = [rng.choice(users) for _ in range(args.n)]
    cache_user = "u0319" if "u0319" in candidate_users() else users[0]

    groups = {}
    # 无缓存：每次重新计算打分矩阵，分别对比逐条解释/批量解释
    groups["no_cache_single"] = run_group(
        "no_cache_single", sample_users, args.n, args.k,
        use_cache=False, use_batch=False, use_score_cache=False)
    # 有缓存：同一请求重复，测缓存命中的端到端开销（单条解释缓存）
    groups["cache_single"] = run_group(
        "cache_single", [cache_user], args.n, args.k,
        use_cache=True, use_batch=False, use_score_cache=True, warmup=True)
    groups["no_cache_batch"] = run_group(
        "no_cache_batch", sample_users, args.n, args.k,
        use_cache=False, use_batch=True, use_score_cache=False)
    # 有缓存 + 批量解释，测缓存命中路径
    groups["cache_batch"] = run_group(
        "cache_batch", [cache_user], args.n, args.k,
        use_cache=True, use_batch=True, use_score_cache=True, warmup=True)

    # 同时记录缓存未命中时单条/批量解释的差别（清空缓存后测第一次请求）
    miss = {}
    for label, batch in (("miss_single", False), ("miss_batch", True)):
        M.ENGINE["cache"].clear()
        _, _, timings = M._recommend_response(cache_user, args.k, use_cache=True,
                                              use_batch=batch, use_score_cache=True)
        miss[label] = {k: round(v * 1000.0, 4) for k, v in timings.items()}

    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "n": args.n,
        "k": args.k,
        "seed": args.seed,
        "backend": M.ENGINE["llm"].backend,
        "model": M.ENGINE["llm"].model,
        "warm_sec": M.ENGINE.get("warm_sec"),
        "note": "时间单位为毫秒；有缓存组测的是预热后的缓存命中路径。",
    }
    result = {"meta": meta, "groups": groups, "miss_first_request_ms": miss}
    with open(os.path.join(args.out, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out, "breakdown.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "phase", "mean_ms", "p50_ms", "p95_ms", "p99_ms"])
        for name, g in groups.items():
            for phase, s in g["phases_ms"].items():
                w.writerow([name, phase, s["mean"], s["p50"], s["p95"], s["p99"]])
            w.writerow([name, "total", g["total_ms"]["mean"], g["total_ms"]["p50"],
                        g["total_ms"]["p95"], g["total_ms"]["p99"]])

    print(json.dumps(meta, ensure_ascii=False, indent=2))
    for name, g in groups.items():
        print(f"{name}: P50={g['total_ms']['p50']}ms P95={g['total_ms']['p95']}ms "
              f"llm_calls/req={g['llm_calls_per_request']}")


if __name__ == "__main__":
    main()
