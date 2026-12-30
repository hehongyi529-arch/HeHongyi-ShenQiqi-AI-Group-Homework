# -*- coding: utf-8 -*-
"""通过真实 HTTP 请求测推荐接口的端到端耗时。

在项目根目录运行：
    python ml/bench_http.py --n 250 --k 10 --seed 42
结果写入 reports/perf/http_bench.json。
"""
import argparse
import http.client
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = 8765


def pct(values, q):
    vals = sorted(values)
    k = min(len(vals) - 1, max(0, int((q * len(vals) + 0.999999)) - 1))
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


def make_client():
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)

    def http_json(path):
        for _ in range(2):
            try:
                conn.request("GET", path)
                r = conn.getresponse()
                body = r.read().decode("utf-8")
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {body[:200]}")
                return json.loads(body)
            except Exception:
                conn.close()
                conn.connect()
        raise RuntimeError("HTTP 请求失败")
    return http_json


def candidate_users(limit=50):
    seen = {}
    with open(os.path.join(ROOT, "data", "interactions.csv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            uid = line.split(",")[0]
            seen[uid] = seen.get(uid, 0) + 1
    all_ids = [f"u{i + 1:04d}" for i in range(320)]
    return [u for u in all_ids if seen.get(u, 0) <= limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "reports", "perf"), exist_ok=True)

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(PORT), "--log-level", "warning"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        http_json = make_client()
        for _ in range(60):
            try:
                http_json("/api/stats")
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("uvicorn 启动超时")

        rng = random.Random(args.seed)
        users = rng.sample(candidate_users(), min(args.n, len(candidate_users())))
        # 未命中路径：不同用户第一次请求
        miss = []
        for uid in users:
            t0 = time.perf_counter()
            data = http_json(f"/api/recommend?user_id={uid}&k={args.k}")
            miss.append((time.perf_counter() - t0) * 1000.0)
            if len(data) != args.k:
                raise RuntimeError(f"{uid} 返回数量异常: {len(data)}")

        # 命中路径：固定用户预热后重复请求
        cache_uid = "u0319"
        first = http_json(f"/api/recommend?user_id={cache_uid}&k={args.k}")
        hit = []
        for _ in range(args.n):
            t0 = time.perf_counter()
            data = http_json(f"/api/recommend?user_id={cache_uid}&k={args.k}")
            hit.append((time.perf_counter() - t0) * 1000.0)

        # 校验候选过滤：接口结果与用户已交互内容不能有交集
        seen = set()
        with open(os.path.join(ROOT, "data", "interactions.csv"), encoding="utf-8") as f:
            next(f)
            for line in f:
                row = line.split(",")
                if row[0] == cache_uid:
                    seen.add(row[1])
        got = {x["item_id"] for x in first}
        stats = http_json("/api/stats")
        result = {
            "meta": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "cpu_count": os.cpu_count(),
                "n": args.n,
                "k": args.k,
                "seed": args.seed,
                "note": "HTTP 端到端耗时，单位为毫秒；与 bench.json 的函数级计时分开。",
            },
            "cache_miss_http_ms": summary(miss),
            "cache_hit_http_ms": summary(hit),
            "cache_uid": cache_uid,
            "candidate_filter": {"returned": len(first), "overlap_with_seen": len(got & seen)},
            "stats": stats,
        }
        with open(os.path.join(ROOT, "reports", "perf", "http_bench.json"), "w",
                  encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
