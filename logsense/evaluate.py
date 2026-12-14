"""Metrics shared by every method. A prediction file is JSONL rows: {id, label, pred (0/1), score (higher = more
anomalous)}; cost and lines come from the run that produced it."""

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score


def prf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def summarize(rows, sessions_by_id, cost=0.0) -> dict:
    y = [r["label"] for r in rows]
    m = prf(y, [r["pred"] for r in rows])
    scores = [r["score"] for r in rows]
    m["pr_auc"] = float(average_precision_score(y, scores)) if 0 < sum(y) < len(y) else float("nan")
    m["n"] = len(rows)
    m["anomalies"] = int(sum(y))
    lines = sum(len(sessions_by_id[r["id"]].lines) for r in rows)
    m["cost_usd"] = cost
    m["usd_per_million_lines"] = cost / lines * 1e6 if lines else 0.0
    # recall per failure category (BGL alert types); a session can carry several
    hit, tot = defaultdict(int), defaultdict(int)
    for r in rows:
        for c in sessions_by_id[r["id"]].categories:
            tot[c] += 1
            hit[c] += r["pred"]
    m["recall_by_category"] = {c: (hit[c] / tot[c], tot[c]) for c in sorted(tot)}
    return m


def write_preds(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_preds(path):
    return [json.loads(l) for l in path.open()]
