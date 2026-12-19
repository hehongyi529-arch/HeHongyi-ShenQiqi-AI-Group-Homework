"""社交正则项的方向核验: 数值验证基线实现的更新是让社交损失上升还是下降。

用法: python ml/check_social_grad.py
输出: reports/recommend_cold/grad_check.json
"""
import json
import os

import numpy as np

import data as D
import recommend as RC
import social_rec as SR
from exp_recommend_cold import build, cold_mask
from train import _leave_out


def social_loss(P, W, i, alpha):
    d = P[i] - P
    return float(alpha * (W[i][:, None] * d ** 2).sum())


def main():
    d = D.load_all("data")
    R, W, users, _ = build(d)
    Rtr, Rte = _leave_out(R, 0.2, seed=42)
    rng = np.random.default_rng(0)
    n, m = Rtr.shape
    k, lr, alpha = 16, 0.01, 0.6
    P = rng.normal(0, 0.1, (n, k))
    i = int(np.where(cold_mask(Rtr))[0][0])
    deg = W.sum(axis=1)[i]
    diff = (W[i][:, None] * (P[i] - P)).sum(axis=0)
    L0 = social_loss(P, W, i, alpha)
    P_base = P.copy()
    P_base[i] += lr * alpha * diff
    P_fix = P.copy()
    P_fix[i] -= lr * alpha * diff / deg
    out = {
        "user": i,
        "cold_user": True,
        "deg": float(deg),
        "loss_before": round(L0, 8),
        "loss_after_baseline_plus": round(social_loss(P_base, W, i, alpha), 8),
        "loss_after_fix_minus": round(social_loss(P_fix, W, i, alpha), 8),
        "note": "基线用 += lr*alpha*diff; 解析梯度为 2*alpha*diff, 下降应取 -= "
    }

    dist = {}
    for name, model in [("socialmf_baseline", RC.SocialMF(k=16, epochs=40, alpha=0.6, seed=42)),
                        ("socialmf_fixnorm", SR.SocialMFv2(k=16, epochs=40, alpha=0.6,
                                                           seed=42, mode="fix_norm"))]:
        model.fit(Rtr, W)
        cm = cold_mask(Rtr)
        dist[name] = {
            "cold": round(SR.social_distance(model.P_, W, cm), 6),
            "warm": round(SR.social_distance(model.P_, W, ~cm), 6),
        }
    out["mean_distance_to_social_mean"] = dist
    os.makedirs("reports/recommend_cold", exist_ok=True)
    with open("reports/recommend_cold/grad_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
