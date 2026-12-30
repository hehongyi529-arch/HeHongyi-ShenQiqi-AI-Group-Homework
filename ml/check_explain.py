# -*- coding: utf-8 -*-
"""3.1-5 可解释性检查：推荐依据可核验、审核证据可回溯。

用法:
    python ml/check_explain.py
结果写入 reports/explain.json。
"""
import json
import os
import platform
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import main as M  # noqa: E402

OUT = os.path.join(ROOT, "reports", "explain.json")


def check_user(uid, k=10):
    out, body, timings = M._recommend_response(
        uid, k, use_cache=False, use_batch=True, use_score_cache=True)
    i = int(uid[1:]) - 1
    seen = set(np.where(M.R[i] > 0)[0].tolist())
    basis_ok = True
    for x in out:
        for b in x.get("reason_basis", []):
            j = int(b["item_id"][1:]) - 1
            if j not in seen or float(b["similarity"]) <= 0:
                basis_ok = False
    first = out[0] if out else {}
    return {
        "returned": len(out),
        "reason_basis_ok": basis_ok,
        "first_item": first.get("item_id"),
        "first_reason": first.get("reason"),
        "first_basis": first.get("reason_basis"),
    }


def check_publish(text):
    res = M.publish({"text": text})
    a = res["audit"]
    span = a.get("evidence_span")
    span_ok = True
    if span:
        span_ok = text[span[0]:span[1]] == a.get("evidence")
    return {
        "text": text,
        "published": res["published"],
        "label": a["label"],
        "confidence": a["confidence"],
        "evidence": a["evidence"],
        "evidence_span": span,
        "span_matches": span_ok,
        "evidence_verified": a["evidence_verified"],
        "degraded": a["degraded"],
        "retries": a["retries"],
        "backend": a["backend"],
    }


def main():
    M._warm()
    data = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "backend": M.ENGINE["llm"].backend,
        "model": M.ENGINE["llm"].model,
        "k": 10,
        "users": {uid: check_user(uid) for uid in ("u0319", "u0001", "u0320")},
        "publish": [
            check_publish("今晚一起去图书馆，顺便加我微信代写作业"),
            check_publish("今晚七点图书馆自习，有人一起吗"),
        ],
    }
    rows = M.audit(limit=10)
    data["audit_rows"] = len(rows)
    data["audit_fields_present"] = all(
        k in (rows[-1] if rows else {})
        for k in ("evidence_span", "evidence_verified", "degraded", "retries"))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
