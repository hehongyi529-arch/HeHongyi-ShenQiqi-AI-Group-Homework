"""社交推荐模块：SocialMF 变体 + 社交增强 ItemKNN。

评分约定与 ml/recommend.py 一致：score 返回 (n_users, n_items) 预测分矩阵。
"""
import numpy as np


def _init(n, m, k, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.1, (n, k)), rng.normal(0, 0.1, (m, k))


class SocialMFv2:
    """SocialMF，支持三种社交正则实现口径，用于定位基线缺陷。

    mode:
      baseline      原样复刻 ml/recommend.py（P += lr*alpha*diff）
      fix_sign      只把符号改成梯度下降
      fix_norm      符号修正 + 按度数归一化（用上基线里计算却未使用的 D）
      user_weight   符号修正 + 度数归一化 + 冷启动用户加大社交权重
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 mode="fix_norm", cold_boost=3.0, cold_th=3):
        self.k, self.epochs, self.lr, self.lam = k, epochs, lr, lam
        self.alpha, self.seed, self.mode = alpha, seed, mode
        self.cold_boost, self.cold_th = cold_boost, cold_th

    def fit(self, R, W):
        n, m = R.shape
        self.P_, self.Q_ = _init(n, m, self.k, self.seed)
        D = W.sum(axis=1)
        deg = D + 1e-9
        n_inter = (R > 0).sum(axis=1)
        per_user_alpha = np.full(n, self.alpha)
        if self.mode == "user_weight":
            per_user_alpha = np.where(n_inter < self.cold_th,
                                      self.alpha * self.cold_boost, self.alpha)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if D[i] <= 0:
                    continue
                diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                if self.mode == "baseline":
                    self.P_[i] += self.lr * self.alpha * diff
                elif self.mode == "fix_sign":
                    self.P_[i] -= self.lr * self.alpha * diff
                else:
                    self.P_[i] -= self.lr * per_user_alpha[i] * diff / deg[i]
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialAugItemKNN:
    """把社交邻居的交互按权重汇总成"扩展画像"，再做物品协同过滤。

    R_aug = R + beta * (W 行归一化 @ R)
    冷启动用户自身几乎没有交互，画像由邻居贡献，因此不再退化为随机分。
    """

    def __init__(self, topk=30, beta=0.6, seed=42):
        self.topk, self.beta, self.seed = topk, beta, seed

    def fit(self, R, W):
        D = W.sum(axis=1, keepdims=True) + 1e-9
        Wn = W / D
        self.R_aug_ = R + self.beta * (Wn @ R)
        num = self.R_aug_.T @ self.R_aug_
        norm = np.sqrt((self.R_aug_ ** 2).sum(axis=0))
        S = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(S, 0.0)
        if self.topk < S.shape[0]:
            for j in range(S.shape[0]):
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        self.S_ = S
        return self

    def score(self, R):
        return self.R_aug_ @ self.S_


class SocialBootMF:
    """社交自举矩阵分解: 冷启动用户的隐向量由社交邻居"传播"得到, 再用自身交互微调。

    步骤:
      1. 只用 warm 用户的交互训练 P/Q;
      2. 冷启动用户的 P 由邻居 P 的加权平均做多轮标签传播(邻居本身也可能是冷的);
      3. 把传播结果当作锚点, 用冷启动用户自己的少量交互做带锚正则的微调,
         避免社交平滑把个体信号抹平。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 cold_th=3, prop_iters=5, refine_epochs=20, anchor_lam=0.1):
        self.k, self.epochs, self.lr, self.lam = k, epochs, lr, lam
        self.alpha, self.seed, self.cold_th = alpha, seed, cold_th
        self.prop_iters = prop_iters
        self.refine_epochs, self.anchor_lam = refine_epochs, anchor_lam

    def fit(self, R, W):
        n, m = R.shape
        cold = (R > 0).sum(axis=1) < self.cold_th
        warm = ~cold
        base = SocialMFv2(k=self.k, epochs=self.epochs, lr=self.lr, lam=self.lam,
                          alpha=self.alpha, seed=self.seed, mode="fix_norm")
        R_warm = R.copy()
        R_warm[cold] = 0.0
        base.fit(R_warm, W)
        self.P_, self.Q_ = base.P_.copy(), base.Q_.copy()
        self.cold_ = cold
        if not cold.any():
            return self
        Wn = W / (W.sum(axis=1, keepdims=True) + 1e-9)
        anchor = self.P_.copy()
        for _ in range(self.prop_iters):
            prop = Wn @ self.P_
            self.P_[cold] = prop[cold]
        anchor[cold] = self.P_[cold].copy()
        # 用自身交互微调, 锚定在社交先验上
        for _ in range(self.refine_epochs):
            for i in np.where(cold)[0]:
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j]
                                             - self.anchor_lam * (self.P_[i] - anchor[i]))
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class Fusion:
    """多模型 z-score 融合, 可选只对冷启动用户生效。"""

    def __init__(self, models, weights=None, cold_only=True, cold_th=3):
        self.models = models
        self.weights = weights or [1.0] * len(models)
        self.cold_only, self.cold_th = cold_only, cold_th

    def fit(self, R, W):
        for m in self.models:
            try:
                m.fit(R, W)
            except TypeError:
                m.fit(R)
        self.cold_ = (R > 0).sum(axis=1) < self.cold_th
        return self

    def score(self, R):
        S = sum(w * _zscore_rows(m.score(R)) for m, w in zip(self.models, self.weights))
        if self.cold_only:
            main = _zscore_rows(self.models[0].score(R))
            S[~self.cold_] = main[~self.cold_]
        return S


class Hybrid:
    """冷启动用户走 social 分支, 其他用户走主模型。"""

    def __init__(self, main, social, cold_th=3):
        self.main, self.social = main, social
        self.cold_th = cold_th

    def fit(self, R, W):
        for m in (self.main, self.social):
            try:
                m.fit(R, W)
            except TypeError:
                m.fit(R)
        self.cold_ = (R > 0).sum(axis=1) < self.cold_th
        return self

    def score(self, R):
        S = self.main.score(R)
        if not self.cold_.any():
            return S
        Ss = _zscore_rows(self.social.score(R))
        S = S.copy()
        S[self.cold_] = Ss[self.cold_]
        return S


class GroupPrior:
    """群体画像兜底: 用同院系(或同 group)用户的平均交互作为推荐分。"""

    def __init__(self, labels, min_count=1):
        self.labels = np.asarray(labels)
        self.min_count = min_count

    def fit(self, R):
        self.S_ = np.zeros_like(R, dtype=float)
        for v in np.unique(self.labels):
            m = self.labels == v
            if m.sum() >= self.min_count:
                self.S_[m] = R[m].mean(axis=0)
        return self

    def score(self, R):
        return self.S_


def social_distance(P, W, mask):
    """用户隐向量与社交邻居加权均值的平均欧氏距离, 用来量化社交平滑是否真的生效。"""
    Wn = W / (W.sum(axis=1, keepdims=True) + 1e-9)
    Pn = Wn @ P
    d = np.linalg.norm(P[mask] - Pn[mask], axis=1)
    return float(d.mean())


def _zscore_rows(S):
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True) + 1e-9
    return (S - mu) / sd
