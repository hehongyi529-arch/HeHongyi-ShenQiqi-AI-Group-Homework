"""数据说明书的所有数字由本脚本生成, 输出 reports/data_profile.json。

用法: python scripts/describe_data.py [--data data] [--out reports/data_profile.json]
只用标准库, 不依赖 numpy/fastapi, 便于答辩现场直接复现。
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
from collections import Counter, defaultdict


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(data_dir):
    users = read_csv(os.path.join(data_dir, "users.csv"))
    items = read_csv(os.path.join(data_dir, "items.csv"))
    social = read_csv(os.path.join(data_dir, "social.csv"))
    inter = read_csv(os.path.join(data_dir, "interactions.csv"))
    texts = read_csv(os.path.join(data_dir, "texts.csv"))
    ctx = read_csv(os.path.join(data_dir, "context.csv"))

    gid = {u["user_id"]: u["group_id"] for u in users}
    per_user = Counter(r["user_id"] for r in inter)
    act = Counter(r["action"] for r in inter)
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    deg_all = [deg.get(u["user_id"], 0) for u in users]
    same_group = sum(1 for e in social if gid[e["src"]] == gid[e["dst"]])
    ages = [int(u["age"]) for u in users]
    signup = [int(u["signup_day"]) for u in users]
    dwell = [int(r["dwell_sec"]) for r in inter]
    ts = sorted(r["ts"] for r in inter)
    pairs = [(r["user_id"], r["item_id"]) for r in inter]
    noise = sum(1 for r in inter if r["is_noise"] == "1")
    week = sum(1 for c in ctx if c["is_weekend"] == "1")
    text_len = [len(t["text"]) for t in texts]
    label_cnt = Counter(t["label"] for t in texts)
    src_cnt = Counter(t["label_source"] for t in texts)
    groupb = Counter(t["label"] for t in texts if t["label_source"] == "groupB")
    empty_rows = sum(
        1
        for rows in (users, items, social, inter, texts, ctx)
        for r in rows
        if any(v is None or str(v).strip() == "" for v in r.values())
    )
    uids = {u["user_id"] for u in users}
    iids = {i["item_id"] for i in items}

    return {
        "generated_by": "scripts/gen_data.py --seed 20260101",
        "row_counts": {n: len(rows) for n, rows in [
            ("users", users), ("items", items), ("social", social),
            ("interactions", inter), ("texts", texts), ("context", ctx)]},
        "file_sha256": {n: sha256(os.path.join(data_dir, n)) for n in [
            "users.csv", "items.csv", "social.csv",
            "interactions.csv", "texts.csv", "context.csv"]},
        "users": {
            "n": len(users),
            "age_min": min(ages), "age_max": max(ages),
            "dept": dict(Counter(u["dept"] for u in users)),
            "device": dict(Counter(u["device"] for u in users)),
            "group_size": dict(Counter(u["group_id"] for u in users)),
            "signup_day_min": min(signup), "signup_day_max": max(signup),
            "signup_day_generator_upper": 120,
        },
        "items": {
            "n": len(items),
            "category": dict(Counter(i["category"] for i in items)),
            "title_example": [items[0]["title"], items[-1]["title"]],
        },
        "social": {
            "n": len(social),
            "weight_min": round(min(float(e["weight"]) for e in social), 3),
            "weight_max": round(max(float(e["weight"]) for e in social), 3),
            "same_group": same_group,
            "cross_group": len(social) - same_group,
            "degree_min": min(deg_all), "degree_max": max(deg_all),
            "degree_mean": round(statistics.mean(deg_all), 2),
            "isolated_users": sum(1 for d in deg_all if d == 0),
        },
        "interactions": {
            "n": len(inter),
            "users_with_interaction": len(per_user),
            "users_without_interaction": [u["user_id"] for u in users if u["user_id"] not in per_user],
            "per_user_min": min(per_user.values()),
            "per_user_max": max(per_user.values()),
            "per_user_mean_over_320": round(len(inter) / len(users), 2),
            "action": dict(act),
            "dwell_min": min(dwell), "dwell_max": max(dwell),
            "ts_first": ts[0][:10], "ts_last": ts[-1][:10],
            "is_noise": noise,
            "is_noise_ratio": round(noise / len(inter), 4),
            "duplicate_pairs": len(pairs) - len(set(pairs)),
        },
        "context": {
            "n": len(ctx),
            "aligned_with_interactions": [c["user_id"] for c in ctx] == [r["user_id"] for r in inter],
            "is_weekend_1": week,
            "is_weekend_means_evening": all(
                (c["is_weekend"] == "1") == (int(c["hour"]) >= 18) for c in ctx),
        },
        "texts": {
            "n": len(texts),
            "label": dict(label_cnt),
            "label_source": dict(src_cnt),
            "second_annotator_ratio": round(src_cnt["groupB"] / len(texts), 4),
            "groupB_by_label": dict(groupb),
            "distinct_text": len({t["text"] for t in texts}),
            "len_min": min(text_len), "len_max": max(text_len),
            "len_mean": round(statistics.mean(text_len), 1),
        },
        "checks": {
            "empty_field_rows": empty_rows,
            "user_id_unique": len(uids) == len(users),
            "item_id_unique": len(iids) == len(items),
            "text_id_unique": len({t["text_id"] for t in texts}) == len(texts),
            "interaction_pairs_unique": len(set(pairs)) == len(pairs),
            "interaction_fk_ok": all(r["user_id"] in uids and r["item_id"] in iids for r in inter),
            "social_fk_ok": all(e["src"] in uids and e["dst"] in uids for e in social),
            "social_edges_unique": len({tuple(sorted((e["src"], e["dst"]))) for e in social}) == len(social),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=os.path.join("reports", "data_profile.json"))
    a = ap.parse_args()
    prof = describe(a.data)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(prof, f, ensure_ascii=False, indent=2)
    print("written:", a.out)
    for k, v in prof["row_counts"].items():
        print(f"  {k:14s} {v}")


if __name__ == "__main__":
    main()
