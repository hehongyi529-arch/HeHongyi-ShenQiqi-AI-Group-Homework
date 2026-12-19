"""3.1 第二部分实验：SocialMF 冷启动失效的复现、归因与改进。

用法:
  python ml/exp_recommend_cold.py            # 主实验(10 个留出种子)
  python ml/exp_recommend_cold.py --sens     # 额外跑超参数敏感性
"""
import argparse
import json
import os
import time

import numpy as np

import data as D
import recommend as RC
import social_rec as SR
from train import _leave_out

OUT_DIR = os.path.join("reports", "recommend_cold")
SPLITS = tuple(range(42, 52))


def build(d):
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    return R, W, users, items


def cold_mask(Rtr, th=3):
    return (Rtr > 0).sum(axis=1) < th


def hit_rate(R_train, R_test, S, mask, k=10):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return 0.0
    ok = 0
    for i in idx:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        if sum(R_test[i, j] for j in cand) > 0:
            ok += 1
    return float(ok / len(idx))


def _eval_scores(S, Rtr, Rte, k=10):
    cm = cold_mask(Rtr)
    warm = ~cm
    return {
        "p@10": RC.precision_at_k(Rtr, Rte, S, k),
        "r@10": RC.recall_at_k(Rtr, Rte, S, k),
        "cold_p@10": RC.cold_start_users(Rtr, Rte, S, k)[0],
        "cold_hit": hit_rate(Rtr, Rte, S, cm, k),
        "warm_p@10": RC.precision_at_k(Rtr, Rte, np.where(warm[:, None], S, -1e9), k),
        "cold_users": int(cm.sum()),
    }


def evaluate(model, Rtr, Rte, W, k=10):
    return _eval_scores(model.score(Rtr), Rtr, Rte, k)


def model_zoo(users, epochs=40, alpha=0.6, beta=0.6, cold_boost=3.0):
    dept = [u["dept"] for u in users]
    return [
        ("popularity", RC.Popularity(), False),
        ("itemknn", RC.ItemKNN(topk=30), False),
        ("mf", RC.MF(k=16, epochs=epochs, seed=42), False),
        ("socialmf_baseline", RC.SocialMF(k=16, epochs=epochs, alpha=alpha, seed=42), True),
        ("socialmf_fixsign", SR.SocialMFv2(k=16, epochs=epochs, alpha=alpha, seed=42,
                                          mode="fix_sign"), True),
        ("socialmf_fixnorm", SR.SocialMFv2(k=16, epochs=epochs, alpha=alpha, seed=42,
                                           mode="fix_norm"), True),
        ("socialmf_fixnorm_a3.6", SR.SocialMFv2(k=16, epochs=epochs,
                                                alpha=round(alpha * 6.07, 2), seed=42,
                                                mode="fix_norm"), True),
        ("socialmf_userweight", SR.SocialMFv2(k=16, epochs=epochs, alpha=alpha, seed=42,
                                              mode="user_weight", cold_boost=cold_boost), True),
        ("socialaug_itemknn", SR.SocialAugItemKNN(topk=30, beta=beta), True),
        ("socialboot_mf", SR.SocialBootMF(k=16, epochs=epochs, alpha=alpha, seed=42), True),
        ("hybrid_socialboot", SR.Hybrid(RC.ItemKNN(topk=30),
                                       SR.SocialBootMF(k=16, epochs=epochs, alpha=alpha,
                                                       seed=42)), True),
        ("hybrid_coldfusion",
         SR.Fusion([RC.ItemKNN(topk=30),
                    SR.GroupPrior(dept),
                    SR.SocialBootMF(k=16, epochs=epochs, alpha=alpha, seed=42)],
                   [1.0, 0.5, 0.5], cold_only=True), True),
    ]


def run_main(d, epochs=40):
    R, W, users, items = build(d)
    rows = []
    for name, model, need_w in model_zoo(users, epochs):
        per = []
        for sp in SPLITS:
            Rtr, Rte = _leave_out(R, 0.2, seed=sp)
            t0 = time.time()
            model.fit(Rtr, W) if need_w else model.fit(Rtr)
            m = _eval_scores(model.score(Rtr), Rtr, Rte)
            m["sec"] = round(time.time() - t0, 1)
            m["split"] = sp
            per.append(m)
        row = {"model": name}
        for key in ["p@10", "r@10", "cold_p@10", "cold_hit", "warm_p@10", "cold_users", "sec"]:
            vals = np.array([p[key] for p in per], dtype=float)
            row[key] = round(float(vals.mean()), 4)
            row[key + "_std"] = round(float(vals.std()), 4)
        row["cold_per_split"] = [p["cold_p@10"] for p in per]
        row["p10_per_split"] = [p["p@10"] for p in per]
        rows.append(row)
        print(f"{name:22s} P@10={row['p@10']:.4f} cold={row['cold_p@10']:.4f}"
              f"(±{row['cold_p@10_std']:.4f}) hit={row['cold_hit']:.3f} "
              f"warm={row['warm_p@10']:.4f} {row['sec']}s", flush=True)

    base = next(r for r in rows if r["model"] == "itemknn")
    for r in rows:
        wins = sum(1 for a, b in zip(r["cold_per_split"], base["cold_per_split"]) if a > b)
        ties = sum(1 for a, b in zip(r["cold_per_split"], base["cold_per_split"]) if a == b)
        r["cold_wins_vs_itemknn"] = f"{wins}/{len(SPLITS)}"
        r["cold_ties_vs_itemknn"] = ties

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "exp_recommend_cold.json"), "w", encoding="utf-8") as f:
        json.dump({"splits": list(SPLITS), "epochs": epochs, "rows": rows},
                  f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "exp_recommend_cold.csv"), "w", encoding="utf-8-sig") as f:
        f.write("model,p@10,cold_p@10,cold_p@10_std,cold_hit,cold_hit_std,r@10,warm_p@10,"
                "cold_wins_vs_itemknn,sec\n")
        for r in rows:
            f.write(f"{r['model']},{r['p@10']},{r['cold_p@10']},{r['cold_p@10_std']},"
                    f"{r['cold_hit']},{r['cold_hit_std']},{r['r@10']},{r['warm_p@10']},"
                    f"{r['cold_wins_vs_itemknn']},{r['sec']}\n")
    return rows


def run_sensitivity(d, epochs=40):
    R, W, users, _ = build(d)
    dept = [u["dept"] for u in users]
    Rtr, Rte = _leave_out(R, 0.2, seed=42)
    grid = {"alpha": [], "beta": [], "cold_boost": [], "fusion_dept_w": []}
    for alpha in [0.0, 0.2, 0.6, 1.2, 2.0]:
        m = SR.SocialMFv2(k=16, epochs=epochs, alpha=alpha, seed=42, mode="fix_norm")
        m.fit(Rtr, W)
        grid["alpha"].append({"alpha": alpha, **{k: round(v, 4)
                                                 for k, v in evaluate(m, Rtr, Rte, W).items()}})
    for beta in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        m = SR.SocialAugItemKNN(topk=30, beta=beta)
        m.fit(Rtr, W)
        grid["beta"].append({"beta": beta, **{k: round(v, 4)
                                              for k, v in evaluate(m, Rtr, Rte, W).items()}})
    for cb in [1.0, 2.0, 3.0, 5.0, 8.0]:
        m = SR.SocialMFv2(k=16, epochs=epochs, alpha=0.6, seed=42,
                          mode="user_weight", cold_boost=cb)
        m.fit(Rtr, W)
        grid["cold_boost"].append({"cold_boost": cb, **{k: round(v, 4)
                                                        for k, v in evaluate(m, Rtr, Rte, W).items()}})
    for wd in [0.0, 0.25, 0.5, 0.75, 1.0]:
        m = SR.Fusion([RC.ItemKNN(topk=30), SR.GroupPrior(dept),
                       SR.SocialBootMF(k=16, epochs=epochs, alpha=0.6, seed=42)],
                      [1.0, wd, 0.5], cold_only=True)
        m.fit(Rtr, W)
        grid["fusion_dept_w"].append({"dept_w": wd, **{k: round(v, 4)
                                                       for k, v in evaluate(m, Rtr, Rte, W).items()}})
    with open(os.path.join(OUT_DIR, "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(grid, f, ensure_ascii=False, indent=2)
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    d = D.load_all("data")
    run_main(d, a.epochs)
    if a.sens:
        run_sensitivity(d, a.epochs)


if __name__ == "__main__":
    main()
