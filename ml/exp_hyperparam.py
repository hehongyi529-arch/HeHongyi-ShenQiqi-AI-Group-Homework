# -*- coding: utf-8 -*-
"""3.1-1 超参数验证实验：逻辑回归网格搜索与 K-Means 选择。

在项目根目录运行：
    python ml/exp_hyperparam.py
结果写入 reports/hparam/ 和 reports/figures/。
"""
import csv
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import cluster as CL  # noqa: E402
import data as D  # noqa: E402
import supervised as SV  # noqa: E402
from train import metrics  # noqa: E402

OUT = os.path.join(ROOT, "reports", "hparam")
os.makedirs(OUT, exist_ok=True)


def logloss(model, X, y):
    P = np.clip(model.predict_proba(X), 1e-12, 1)
    return float(-np.log(P[np.arange(len(y)), y]).mean())


def fit_buggy_lr(X, y, lr, l2, epochs=400):
    """按基线代码原来的梯度写法复现，用于和修正后的实现做对比。"""
    n = len(y)
    n_cls = int(y.max()) + 1
    w = np.zeros((X.shape[1], n_cls))
    b = np.zeros(n_cls)
    Y = SV._onehot(y, n_cls)
    history = []
    for _ in range(epochs):
        P = SV._softmax(X @ w + b)
        err = P - Y
        loss = (-(Y * np.log(np.clip(P, 1e-12, 1))).sum(axis=1).mean()
                + 0.5 * l2 * float((w ** 2).sum()))
        history.append(float(loss))
        w -= lr * (X.T @ err + l2 * w)
        b -= lr * err.mean(axis=0)
    class _Model:
        pass
    m = _Model()
    m.w_, m.b_, m.n_cls_ = w, b, n_cls
    m.predict = lambda XX: (XX @ w + b).argmax(axis=1)
    m.predict_proba = lambda XX: SV._softmax(XX @ w + b)
    return m, history


def kmeans_trace(X, k, seed=42, iters=100):
    """和 cluster.kmeans 同一套更新方式，额外记录每次迭代后的 inertia。"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.zeros(len(X), dtype=int)
    trace = []
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
        trace.append(float(((X - C[labels]) ** 2).sum()))
    return trace


def run_lr(d):
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    train, test = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    sub_train, val = D.train_test_split(train, 0.2, seed=7)
    Xtr, ytr = X[sub_train], y[sub_train]
    Xval, yval = X[val], y[val]
    Xfull, yfull = X[train], y[train]
    Xte, yte = X[test], y[test]

    lr_grid = [0.05, 0.1, 0.2, 0.5, 1.0]
    l2_grid = [0.0001, 0.001, 0.01, 0.1, 1.0]
    rows = []
    histories = {}
    for lr in lr_grid:
        for l2 in l2_grid:
            t0 = time.perf_counter()
            m_val = SV.LogisticRegression(lr=lr, l2=l2, epochs=400).fit(Xtr, ytr)
            val_metric = metrics(yval, m_val.predict(Xval))
            val_ll = logloss(m_val, Xval, yval)
            m_full = SV.LogisticRegression(lr=lr, l2=l2, epochs=400).fit(Xfull, yfull)
            test_metric = metrics(yte, m_full.predict(Xte))
            test_ll = logloss(m_full, Xte, yte)
            rows.append({
                "lr": lr, "l2": l2,
                "val_accuracy": val_metric["accuracy"],
                "val_macro_f1": val_metric["macro_f1"],
                "val_logloss": round(val_ll, 4),
                "test_accuracy": test_metric["accuracy"],
                "test_macro_f1": test_metric["macro_f1"],
                "test_logloss": round(test_ll, 4),
                "final_train_loss": round(float(m_full.loss_history_[-1]), 4),
                "sec": round(time.perf_counter() - t0, 2),
            })
            histories[f"{lr}:{l2}"] = [round(x, 6) for x in m_full.loss_history_]

    # 先看验证集 Macro-F1，并列时看验证集 logloss（越小越好）
    best = min(rows, key=lambda r: (-r["val_macro_f1"], r["val_logloss"], r["l2"]))
    summary = {
        "data": {"n_texts": len(y), "n_features": int(X.shape[1]), "labels": labels,
                 "n_sub_train": len(sub_train), "n_val": len(val),
                 "n_train_full": len(train), "n_test": len(test),
                 "split_seed": 7},
        "grid": {"lr": lr_grid, "l2": l2_grid, "epochs": 400},
        "selection_rule": "val_macro_f1 最大；并列时 val_logloss 最小",
        "selected": best,
        "rows": rows,
    }
    with open(os.path.join(OUT, "lr_search.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "lr_search.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "lr_convergence.json"), "w", encoding="utf-8") as f:
        json.dump({"lr_grid": lr_grid, "l2_grid": l2_grid, "histories": histories}, f,
                  ensure_ascii=False)

    # 原代码梯度写法和修正后写法的收敛对比
    check_cfg = {"lr": best["lr"], "l2": best["l2"], "epochs": 400}
    m_fixed = SV.LogisticRegression(**check_cfg).fit(Xtr, ytr)
    m_buggy, buggy_hist = fit_buggy_lr(Xtr, ytr, best["lr"], best["l2"], 400)
    check = {
        "config": check_cfg,
        "fixed": {
            "history": [round(x, 6) for x in m_fixed.loss_history_],
            "val_accuracy": metrics(yval, m_fixed.predict(Xval))["accuracy"],
            "val_macro_f1": metrics(yval, m_fixed.predict(Xval))["macro_f1"],
            "val_logloss": round(logloss(m_fixed, Xval, yval), 4),
        },
        "baseline": {
            "history": [round(x, 6) for x in buggy_hist],
            "val_accuracy": metrics(yval, m_buggy.predict(Xval))["accuracy"],
            "val_macro_f1": metrics(yval, m_buggy.predict(Xval))["macro_f1"],
            "val_logloss": round(logloss(m_buggy, Xval, yval), 4),
        },
    }
    with open(os.path.join(OUT, "lr_gradient_check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, ensure_ascii=False, indent=2)
    print("LR selected:", best)
    print("gradient check:", check["fixed"]["val_macro_f1"], check["baseline"]["val_macro_f1"])
    return best


def run_kmeans(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    ks = [2, 3, 4, 5, 6, 8]
    seeds = list(range(42, 52))
    rows = []
    for k in ks:
        for seed in seeds:
            labels, C, inertia = CL.kmeans(X, k, seed=seed)
            s = CL.silhouette(X, labels)
            sizes = [int((labels == j).sum()) for j in range(k)]
            rows.append({"k": k, "seed": seed, "silhouette": round(float(s), 4),
                         "inertia": round(float(inertia), 2),
                         "cluster_sizes": ";".join(str(x) for x in sizes)})
    with open(os.path.join(OUT, "kmeans_search.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for k in ks:
        vals = [r for r in rows if r["k"] == k]
        sil = [r["silhouette"] for r in vals]
        ine = [r["inertia"] for r in vals]
        summary.append({"k": k, "sil_mean": round(float(np.mean(sil)), 4),
                        "sil_std": round(float(np.std(sil)), 4),
                        "inertia_mean": round(float(np.mean(ine)), 2),
                        "inertia_std": round(float(np.std(ine)), 2)})
    best = max(summary, key=lambda r: r["sil_mean"])
    traces = {}
    for k in [2, 3, 4, 5, 6]:
        traces[str(k)] = [round(x, 2) for x in kmeans_trace(X, k, seed=42)]
    with open(os.path.join(OUT, "kmeans_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"data": {"users": len(d["users"]), "items": len(d["items"]),
                            "n_interactions": len(d["inter"])},
                   "ks": ks, "seeds": seeds, "summary": summary,
                   "best_k": best["k"], "best_silhouette": best["sil_mean"]}, f,
                  ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "kmeans_convergence.json"), "w", encoding="utf-8") as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)
    print("KMeans summary:", summary)
    return summary


def main():
    d = D.load_all(os.path.join(ROOT, "data"))
    t0 = time.time()
    lr_best = run_lr(d)
    kmeans_summary = run_kmeans(d)
    meta = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "sec": round(time.time() - t0, 1),
            "lr_selected": lr_best, "kmeans_summary": kmeans_summary}
    with open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("done in", meta["sec"], "s ->", OUT)


if __name__ == "__main__":
    main()
