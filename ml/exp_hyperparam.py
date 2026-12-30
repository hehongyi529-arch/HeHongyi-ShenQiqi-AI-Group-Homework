# -*- coding: utf-8 -*-
"""3.1-1 超参数验证实验：逻辑回归网格搜索与 K-Means 选择。

默认一次跑完全部阶段并写出全部结果文件；也可以用 --stage 单独跑某个阶段，
便于分步复现与逐项检查。阶段名见 STAGES。
"""
import argparse
import csv
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import cluster as CL
import data as D
import supervised as SV
from train import metrics

OUT = os.path.join(ROOT, "reports", "hparam")
os.makedirs(OUT, exist_ok=True)

STAGES = ("lr-grid", "lr-summary", "lr-convergence", "lr-gradient-check",
          "kmeans-search", "kmeans-summary", "kmeans-convergence", "meta")
LR_GRID = [0.05, 0.1, 0.2, 0.5, 1.0]
L2_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0]
LR_EPOCHS = 400
KS = [2, 3, 4, 5, 6, 8]
KMEANS_SEEDS = list(range(42, 52))


def logloss(model, X, y):
    P = np.clip(model.predict_proba(X), 1e-12, 1)
    return float(-np.log(P[np.arange(len(y)), y]).mean())


def fit_buggy_lr(X, y, lr, l2, epochs=400):
    """按原来代码的写法复现，用来对比梯度修正前后的效果。"""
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
    """和 cluster.kmeans 一样的更新方式，记录每轮迭代后的 inertia。"""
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


def lr_setup(d):
    X, y, vocab, labels = D.build_text_matrix(d["texts"])
    train, test = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    sub_train, val = D.train_test_split(train, 0.2, seed=7)
    return {
        "Xtr": X[sub_train], "ytr": y[sub_train],
        "Xval": X[val], "yval": y[val],
        "Xfull": X[train], "yfull": y[train],
        "Xte": X[test], "yte": y[test],
        "data": {"n_texts": len(y), "n_features": int(X.shape[1]), "labels": labels,
                 "n_sub_train": len(sub_train), "n_val": len(val),
                 "n_train_full": len(train), "n_test": len(test), "split_seed": 7},
    }


def lr_grid(s):
    rows = []
    histories = {}
    for lr in LR_GRID:
        for l2 in L2_GRID:
            m_val = SV.LogisticRegression(lr=lr, l2=l2, epochs=LR_EPOCHS).fit(s["Xtr"], s["ytr"])
            val_metric = metrics(s["yval"], m_val.predict(s["Xval"]))
            val_ll = logloss(m_val, s["Xval"], s["yval"])
            m_full = SV.LogisticRegression(lr=lr, l2=l2, epochs=LR_EPOCHS).fit(s["Xfull"], s["yfull"])
            test_metric = metrics(s["yte"], m_full.predict(s["Xte"]))
            test_ll = logloss(m_full, s["Xte"], s["yte"])
            rows.append({
                "lr": lr, "l2": l2,
                "val_accuracy": val_metric["accuracy"],
                "val_macro_f1": val_metric["macro_f1"],
                "val_logloss": round(val_ll, 4),
                "test_accuracy": test_metric["accuracy"],
                "test_macro_f1": test_metric["macro_f1"],
                "test_logloss": round(test_ll, 4),
                "final_train_loss": round(float(m_full.loss_history_[-1]), 4),
            })
            histories[f"{lr}:{l2}"] = [round(x, 6) for x in m_full.loss_history_]
    best = min(rows, key=lambda r: (-r["val_macro_f1"], r["val_logloss"], r["l2"]))
    summary = {
        "data": s["data"],
        "grid": {"lr": LR_GRID, "l2": L2_GRID, "epochs": LR_EPOCHS},
        "selection_rule": "val_macro_f1 最大；并列时 val_logloss 最小",
        "selected": best,
        "rows": rows,
    }
    return rows, histories, summary, best


def run_lr_grid(d):
    s = lr_setup(d)
    rows, _, _, _ = lr_grid(s)
    with open(os.path.join(OUT, "lr_search.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_lr_summary(d):
    s = lr_setup(d)
    _, _, summary, _ = lr_grid(s)
    with open(os.path.join(OUT, "lr_search.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def run_lr_convergence(d):
    s = lr_setup(d)
    _, histories, _, _ = lr_grid(s)
    with open(os.path.join(OUT, "lr_convergence.json"), "w", encoding="utf-8") as f:
        json.dump({"lr_grid": LR_GRID, "l2_grid": L2_GRID, "histories": histories}, f,
                  ensure_ascii=False)


def run_lr_gradient_check(d):
    s = lr_setup(d)
    _, _, _, best = lr_grid(s)
    check_cfg = {"lr": best["lr"], "l2": best["l2"], "epochs": LR_EPOCHS}
    m_fixed = SV.LogisticRegression(**check_cfg).fit(s["Xtr"], s["ytr"])
    m_buggy, buggy_hist = fit_buggy_lr(s["Xtr"], s["ytr"], best["lr"], best["l2"], LR_EPOCHS)
    fixed_pred = m_fixed.predict(s["Xval"])
    buggy_pred = m_buggy.predict(s["Xval"])
    check = {
        "config": check_cfg,
        "fixed": {
            "history": [round(x, 6) for x in m_fixed.loss_history_],
            "val_accuracy": metrics(s["yval"], fixed_pred)["accuracy"],
            "val_macro_f1": metrics(s["yval"], fixed_pred)["macro_f1"],
            "val_logloss": round(logloss(m_fixed, s["Xval"], s["yval"]), 4),
        },
        "baseline": {
            "history": [round(x, 6) for x in buggy_hist],
            "val_accuracy": metrics(s["yval"], buggy_pred)["accuracy"],
            "val_macro_f1": metrics(s["yval"], buggy_pred)["macro_f1"],
            "val_logloss": round(logloss(m_buggy, s["Xval"], s["yval"]), 4),
        },
    }
    with open(os.path.join(OUT, "lr_gradient_check.json"), "w", encoding="utf-8") as f:
        json.dump(check, f, ensure_ascii=False, indent=2)


def kmeans_features(d):
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    return R, X


def kmeans_rows(X):
    rows = []
    for k in KS:
        for seed in KMEANS_SEEDS:
            labels, C, inertia = CL.kmeans(X, k, seed=seed)
            s = CL.silhouette(X, labels)
            sizes = [int((labels == j).sum()) for j in range(k)]
            rows.append({"k": k, "seed": seed, "silhouette": round(float(s), 4),
                         "inertia": round(float(inertia), 2),
                         "cluster_sizes": ";".join(str(x) for x in sizes)})
    summary = []
    for k in KS:
        vals = [r for r in rows if r["k"] == k]
        sil = [r["silhouette"] for r in vals]
        ine = [r["inertia"] for r in vals]
        summary.append({"k": k, "sil_mean": round(float(np.mean(sil)), 4),
                        "sil_std": round(float(np.std(sil)), 4),
                        "inertia_mean": round(float(np.mean(ine)), 2),
                        "inertia_std": round(float(np.std(ine)), 2)})
    best = max(summary, key=lambda r: r["sil_mean"])
    return rows, summary, best


def run_kmeans_search(d):
    R, X = kmeans_features(d)
    rows, _, _ = kmeans_rows(X)
    with open(os.path.join(OUT, "kmeans_search.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_kmeans_summary(d):
    R, X = kmeans_features(d)
    rows, summary, best = kmeans_rows(X)
    with open(os.path.join(OUT, "kmeans_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"data": {"users": R.shape[0], "items": R.shape[1],
                            "n_interactions": int(R.sum())},
                   "ks": KS, "seeds": KMEANS_SEEDS, "summary": summary,
                   "best_k": best["k"], "best_silhouette": best["sil_mean"]}, f,
                  ensure_ascii=False, indent=2)


def run_kmeans_convergence(d):
    R, X = kmeans_features(d)
    traces = {}
    for k in [2, 3, 4, 5, 6]:
        traces[str(k)] = [round(x, 2) for x in kmeans_trace(X, k, seed=42)]
    with open(os.path.join(OUT, "kmeans_convergence.json"), "w", encoding="utf-8") as f:
        json.dump(traces, f, ensure_ascii=False, indent=2)


def _timing_path():
    return os.path.join(tempfile.gettempdir(), "campus_llm_app_hparam_timings.json")


def _read_timings():
    try:
        with open(_timing_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _record_timing(stage, sec):
    data = _read_timings()
    data[stage] = round(float(sec), 2)
    with open(_timing_path(), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_meta(stage_sec):
    meta = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "stage_sec": stage_sec,
            "sec": round(float(sum(stage_sec.values())), 1)}
    with open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def run_meta(d):
    write_meta(_read_timings())


STAGE_FUNCS = {
    "lr-grid": run_lr_grid,
    "lr-summary": run_lr_summary,
    "lr-convergence": run_lr_convergence,
    "lr-gradient-check": run_lr_gradient_check,
    "kmeans-search": run_kmeans_search,
    "kmeans-summary": run_kmeans_summary,
    "kmeans-convergence": run_kmeans_convergence,
    "meta": run_meta,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all",) + STAGES, default="all",
                    help="只跑某一阶段并只写对应结果；默认 all 跑全部")
    a = ap.parse_args()
    d = D.load_all(os.path.join(ROOT, "data"))
    if a.stage == "all":
        stage_sec = {}
        for name in STAGES:
            if name == "meta":
                continue
            t0 = time.perf_counter()
            STAGE_FUNCS[name](d)
            stage_sec[name] = round(time.perf_counter() - t0, 2)
        write_meta(stage_sec)
        print("all stages done ->", OUT)
        return
    t0 = time.perf_counter()
    STAGE_FUNCS[a.stage](d)
    elapsed = round(time.perf_counter() - t0, 2)
    if a.stage != "meta":
        _record_timing(a.stage, elapsed)
    print("stage %s done in %.2fs" % (a.stage, elapsed))


if __name__ == "__main__":
    main()
