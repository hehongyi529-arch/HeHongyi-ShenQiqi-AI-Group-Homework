"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")


class TTLCache:
    """带容量上限、LRU 淘汰和过期时间的缓存。"""

    def __init__(self, maxsize=1024, ttl=60.0):
        self.maxsize = maxsize
        self.ttl = ttl
        self.data = OrderedDict()
        self.hit = 0
        self.miss = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            item = self.data.get(key)
            if item is None:
                self.miss += 1
                return None
            expire_at, value = item
            if expire_at <= time.monotonic():
                del self.data[key]
                self.miss += 1
                return None
            self.data.move_to_end(key)
            self.hit += 1
            return value

    def put(self, key, value):
        with self.lock:
            self.data[key] = (time.monotonic() + self.ttl, value)
            self.data.move_to_end(key)
            while len(self.data) > self.maxsize:
                self.data.popitem(last=False)

    def clear(self):
        with self.lock:
            self.data.clear()
            self.hit = 0
            self.miss = 0

    def stats(self):
        with self.lock:
            total = self.hit + self.miss
            return {"size": len(self.data), "hit": self.hit, "miss": self.miss,
                    "hit_rate": round(self.hit / total, 4) if total else 0.0}


ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": TTLCache(), "audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["scores"] = ENGINE["rec"].score(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


def _get_scores():
    S = ENGINE.get("scores")
    if S is None:
        S = ENGINE["rec"].score(R)
        ENGINE["scores"] = S
    return S


def _reason_basis(i, j, top_n=2):
    """返回推荐的核验依据：用户已交互内容中与该物品最相似的若干条。"""
    rec = ENGINE.get("rec")
    sim = getattr(rec, "S_", None)
    seen = np.where(R[i] > 0)[0]
    if sim is None or len(seen) == 0:
        return []
    row = sim[j].copy()
    topk = getattr(rec, "topk", None)
    if topk and topk < len(row):
        keep = np.argsort(row)[::-1][:topk]
        mask = np.zeros(len(row), dtype=bool)
        mask[keep] = True
        row[~mask] = 0.0
    pairs = [(int(k), float(row[k])) for k in seen if row[k] > 0]
    pairs.sort(key=lambda x: -x[1])
    out = []
    for k, s in pairs[:top_n]:
        it = DATA["items"][k]
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "similarity": round(s, 4)})
    return out


def _recommend_core(user_id, k, use_batch=True, use_score_cache=True):
    i = int(user_id[1:]) - 1
    t0 = time.perf_counter()
    S = _get_scores() if use_score_cache else ENGINE["rec"].score(R)
    t1 = time.perf_counter()
    order = np.argsort(S[i])[::-1]
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    # 基线实现此处写成 R[i, j] > 0，实际保留的是已交互内容，与注释相反；
    # 已改为 == 0，属于任务书要求逐条指出的“注释与实现不一致”。
    cand = [j for j in order if R[i, j] == 0][:k]
    t2 = time.perf_counter()
    items = []
    seen = np.where(R[i] > 0)[0]
    for j in cand:
        it = DATA["items"][j]
        if len(seen) == 0:
            hint = f"你还没有交互记录，先按《{it['category']}》分类给你看看"
        else:
            hint = f"与你关注方向相近的《{it['category']}》内容"
        items.append((j, it, hint, _reason_basis(i, j)))
    titles = [it["title"] for _, it, _, _ in items]
    hints = [hint for _, _, hint, _ in items]
    if use_batch:
        reasons = ENGINE["llm"].batch_explain(user_id, titles, hints)
        if len(reasons) != len(titles):
            reasons = [ENGINE["llm"].explain(user_id, t, h) for t, h in zip(titles, hints)]
    else:
        reasons = [ENGINE["llm"].explain(user_id, t, h) for t, h in zip(titles, hints)]
    t3 = time.perf_counter()
    out = []
    for (j, it, _, basis), reason in zip(items, reasons):
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": reason, "reason_basis": basis})
    t4 = time.perf_counter()
    body = json.dumps(out, ensure_ascii=False)
    t5 = time.perf_counter()
    timings = {"score": t1 - t0, "rank": t2 - t1, "explain": t3 - t2,
               "serialize": t5 - t4}
    return out, body, timings


def _recommend_response(user_id, k, use_cache=True, use_batch=True, use_score_cache=True):
    ck = f"{user_id}:{k}"
    if use_cache:
        cached = ENGINE["cache"].get(ck)
        if cached is not None:
            t0 = time.perf_counter()
            body = json.dumps(cached, ensure_ascii=False)
            t1 = time.perf_counter()
            timings = {"score": 0.0, "rank": 0.0, "explain": 0.0,
                       "serialize": t1 - t0}
            return cached, body, timings
    out, body, timings = _recommend_core(user_id, k, use_batch=use_batch,
                                         use_score_cache=use_score_cache)
    if use_cache:
        ENGINE["cache"].put(ck, out)
    return out, body, timings


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    if not llm_client.audit_is_valid(res):
        raise HTTPException(500, "audit schema broken")
    record = {"text": text, **res,
              "evidence_in_text": bool(res["evidence"]) and res["evidence"] in text}
    ENGINE["audit"].append(record)
    return {"audit": record, "published": res["label"] == "normal"}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    out, _, _ = _recommend_response(user_id, k, use_cache=True, use_batch=True,
                                    use_score_cache=True)
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20, only_violation: bool = False, only_degraded: bool = False):
    """审核流水: 可按违规、按降级筛选, 便于界面回溯证据。"""
    rows = ENGINE["audit"]
    if only_violation:
        rows = [r for r in rows if r["label"] != "normal"]
    if only_degraded:
        rows = [r for r in rows if r.get("degraded")]
    return rows[-limit:]


@app.get("/api/stats")
def stats():
    audit_rows = ENGINE["audit"]
    violation = [r for r in audit_rows if r["label"] != "normal"]
    verified = [r for r in violation if r.get("evidence_verified")]
    cache_stats = ENGINE["cache"].stats()
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"),
            "cache_size": cache_stats["size"],
            "cache_hit": cache_stats["hit"],
            "cache_miss": cache_stats["miss"],
            "cache_hit_rate": cache_stats["hit_rate"],
            "audit_total": len(audit_rows),
            "audit_violation": len(violation),
            "evidence_verified": len(verified),
            "audit_retries": ENGINE["llm"].retries,
            "audit_degraded": ENGINE["llm"].degraded}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)