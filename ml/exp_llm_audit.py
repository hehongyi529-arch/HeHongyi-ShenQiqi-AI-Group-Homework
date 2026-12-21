"""3.1 第三部分实验: 大模型审核结构化输出、证据回溯、重试与降级。

三个场景, 每个场景都给出"基线实现"与"改造后实现"的对照:
  A 正常运行     全量 900 条, 比较结构化字段、证据有效性
  B 解析失败注入  20% 的模型输出被截断成非法 JSON, 比较重试与准确率保有
  C 后端不可达    线上后端连不上, 比较降级是否可观测

用法:
  python ml/exp_llm_audit.py
  python ml/exp_llm_audit.py --sweep

输出:
  reports/llm_audit/exp_llm_audit.json
  reports/llm_audit/exp_llm_audit.csv
  reports/llm_audit/retry_sweep.json
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np

import data as D
import llm_client

OUT = os.path.join("reports", "llm_audit")
BROKEN = '{"label": "ad", "confidence": 0.6'
BASE_TRIGGERS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "配"),
    "privacy": ("身份证", "手机号", "住址", "钥匙"),
}


class BaselineClient:
    """复刻基线实现: 证据取 text[:12], 解析失败直接判 normal, 无重试无校验。"""

    backend = "mock"
    model = "rule-mock-v1"

    def __init__(self):
        self.calls = 0
        self.retries = 0
        self.degraded = 0

    @staticmethod
    def _label(text):
        if llm_client.AD_PAT.search(text):
            return "ad"
        if llm_client.ABUSE_PAT.search(text):
            return "abuse"
        if llm_client.PRIVACY_PAT.search(text):
            return "privacy"
        return "normal"

    def moderate(self, text):
        self.calls += 1
        raw = json.dumps({"label": self._label(text), "confidence": 0.62})
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
        label = obj.get("label", "normal")
        obj["evidence"] = text[:12] if label != "normal" else ""
        return obj


class FlakyBaseline(BaselineClient):
    """基线 + 按比例返回非法 JSON, 用来暴露"没有重试"的后果。"""

    def __init__(self, rate=0.2, seed=2026):
        super().__init__()
        self.rate = rate
        self.rng = np.random.default_rng(seed)

    def moderate(self, text):
        self.calls += 1
        raw = BROKEN if self.rng.random() < self.rate else \
            json.dumps({"label": self._label(text), "confidence": 0.62})
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
        label = obj.get("label", "normal")
        obj["evidence"] = text[:12] if label != "normal" else ""
        return obj


class OfflineBaseline(BaselineClient):
    """基线在线上后端不可达时的表现: 静默退回规则, 外部无从得知。"""

    backend = "local"
    model = "Qwen2.5-7B-Instruct"


class FlakyPatched(llm_client.LLMClient):
    """改造后 + 同样的非法 JSON 注入, 检验重试链路。"""

    def __init__(self, rate=0.2, seed=2026):
        super().__init__(backend="mock")
        self.rate = rate
        self.rng = np.random.default_rng(seed)

    def _mock(self, messages):
        system = messages[0]["content"] if messages else ""
        if "解释生成器" in system:
            return super()._mock(messages)
        if self.rng.random() < self.rate:
            return BROKEN
        return super()._mock(messages)


def macro_f1(y, p):
    f1s = []
    for c in set(y):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return round(float(np.mean(f1s)), 4)


def has_trigger(evidence, label):
    if not evidence:
        return False
    return any(k in evidence for k in BASE_TRIGGERS.get(label, ()))


def evaluate(cli, rows):
    t0 = time.time()
    preds = [cli.moderate(r["text"]) for r in rows]
    y = np.array([r["label"] for r in rows])
    p = np.array([r["label"] for r in preds])

    violation = [i for i in range(len(rows)) if y[i] != "normal"]
    pred_non_normal = [i for i in range(len(rows)) if p[i] != "normal"]
    ev_in_text = sum(1 for i in pred_non_normal
                     if preds[i].get("evidence") and preds[i]["evidence"] in rows[i]["text"])
    ev_trigger = sum(1 for i in pred_non_normal
                     if has_trigger(preds[i].get("evidence", ""), p[i]))
    # 统一标尺: 与 ml/train.py 的 evidence_verified 完全同函数、同分母(真实违规数)、
# 同标签口径(用预测标签校验"证据是否支持模型给出的结论"), 保证两边结果可对齐核验。
    ev_verified_true = sum(
        1 for i in violation
        if llm_client.verify_evidence(rows[i]["text"], preds[i].get("evidence", ""), p[i]))
    schema_ok = sum(1 for r in preds if set(llm_client.AUDIT_FIELDS) <= set(r))
    # 只统计"真的发生了降级且被显式标记"的比例; 仅存在 degraded 字段不算。
    degraded_marked = sum(1 for r in preds if r.get("degraded") is True)
    lengths = [len(r["evidence"]) for r in preds if r.get("evidence")]

    return {
        "n": len(rows),
        "accuracy": round(float((y == p).mean()), 4),
        "macro_f1": macro_f1(y, p),
        "violation_true": len(violation),
        "pred_non_normal": len(pred_non_normal),
        "evidence_in_text_rate": round(ev_in_text / max(1, len(pred_non_normal)), 4),
        "evidence_trigger_rate": round(ev_trigger / max(1, len(pred_non_normal)), 4),
        "evidence_verified_rate": round(ev_verified_true / max(1, len(violation)), 4),
        "schema_complete_rate": round(schema_ok / max(1, len(rows)), 4),
        "degraded_marked_rate": round(degraded_marked / max(1, len(rows)), 4),
        "retries": cli.retries,
        "degraded": cli.degraded,
        "evidence_len_mean": round(sum(lengths) / max(1, len(lengths)), 2),
        "calls": cli.calls,
        "sec": round(time.time() - t0, 2),
    }


def run_sweep(rows, rates=(0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)):
    out = []
    for rate in rates:
        base = evaluate(FlakyBaseline(rate=rate, seed=2026), rows)
        patch = evaluate(FlakyPatched(rate=rate, seed=2026), rows)
        out.append({"broken_rate": rate,
                    "baseline_accuracy": base["accuracy"],
                    "patched_accuracy": patch["accuracy"],
                    "baseline_retries": base["retries"],
                    "patched_retries": patch["retries"]})
        print(f"  注入 {rate:.0%} -> 基线 {base['accuracy']:.4f} / 改造 {patch['accuracy']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    d = D.load_all("data")
    rows = d["texts"]
    sample = rows[:200]

    print("[A] 正常运行, 全量 900 条")
    res_a_base = evaluate(BaselineClient(), rows)
    print(f"  基线: acc={res_a_base['accuracy']}, 证据含触发词率={res_a_base['evidence_trigger_rate']},"
          f" 证据验证率={res_a_base['evidence_verified_rate']}")
    res_a_new = evaluate(llm_client.LLMClient(), rows)
    print(f"  改造: acc={res_a_new['accuracy']}, 证据含触发词率={res_a_new['evidence_trigger_rate']},"
          f" 证据验证率={res_a_new['evidence_verified_rate']}")

    print("[B] 注入 20% 非法 JSON, 200 条")
    res_b_base = evaluate(FlakyBaseline(rate=0.2, seed=2026), sample)
    print(f"  基线: acc={res_b_base['accuracy']}, 降级标记率={res_b_base['degraded_marked_rate']}")
    res_b_new = evaluate(FlakyPatched(rate=0.2, seed=2026), sample)
    print(f"  改造: acc={res_b_new['accuracy']}, 重试={res_b_new['retries']}")

    print("[C] 线上后端不可达, 200 条")
    res_c_base = evaluate(OfflineBaseline(), sample)
    print(f"  基线: acc={res_c_base['accuracy']}, 降级标记率={res_c_base['degraded_marked_rate']}")
    offline = llm_client.LLMClient(backend="local", base_url="http://127.0.0.1:9/v1")
    res_c_new = evaluate(offline, sample)
    print(f"  改造: acc={res_c_new['accuracy']}, 降级标记率={res_c_new['degraded_marked_rate']}")

    result = {
        "A_normal_full": {"baseline": res_a_base, "patched": res_a_new},
        "B_broken_json_200": {"baseline": res_b_base, "patched": res_b_new},
        "C_offline_200": {"baseline": res_c_base, "patched": res_c_new},
        "seeds": {"flaky": 2026},
    }
    with open(os.path.join(OUT, "exp_llm_audit.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUT, "exp_llm_audit.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene", "impl", "n", "accuracy", "macro_f1",
                    "evidence_in_text_rate", "evidence_trigger_rate",
                    "evidence_verified_rate", "schema_complete_rate",
                    "degraded_marked_rate", "retries", "degraded",
                    "evidence_len_mean"])
        for scene, key in (("A_normal_full", "A_normal_full"),
                           ("B_broken_json", "B_broken_json_200"),
                           ("C_offline", "C_offline_200")):
            for impl in ("baseline", "patched"):
                r = result[key][impl]
                w.writerow([scene, impl, r["n"], r["accuracy"], r["macro_f1"],
                            r["evidence_in_text_rate"], r["evidence_trigger_rate"],
                            r["evidence_verified_rate"], r["schema_complete_rate"],
                            r["degraded_marked_rate"], r["retries"], r["degraded"],
                            r["evidence_len_mean"]])

    if a.sweep:
        print("[D] 非法 JSON 比例扫描, 200 条")
        sweep = run_sweep(sample)
        with open(os.path.join(OUT, "retry_sweep.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": 2026, "n": len(sample), "grid": sweep},
                      f, ensure_ascii=False, indent=2)

    print("done ->", OUT)


if __name__ == "__main__":
    main()