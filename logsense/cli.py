"""logsense prepare | classical | llm | hybrid | report  (each step resumable; results under results/)

logsense prepare  --system BGL --n 20000
logsense classical --system BGL
logsense llm --system BGL --model claude-haiku-5-5 --variant zero      # full test split
logsense llm --system BGL --model claude-sonnet-5-5 --variant zero --subset 2000
logsense hybrid --system BGL --flag-top 0.05
logsense report
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from . import classical, datasets, evaluate, llm, report

DATA, RES = Path("data"), Path("results")


def sessions_path(system):
    return DATA / f"{system.lower()}_sessions.jsonl"


def load_split(system):
    ss = datasets.load(sessions_path(system))
    return datasets.split(ss, 0.5)


def subset(test, k, seed=1):
    """A fixed random subset of the test split at its natural anomaly rate (same subset for every method)."""
    if not k or k >= len(test):
        return test
    return sorted(random.Random(seed).sample(test, k), key=lambda s: s.order)


def cmd_prepare(a):
    raw = DATA / "raw"
    ss = datasets.load_hdfs(raw, a.n) if a.system == "HDFS" else datasets.load_bgl(raw, a.n, a.window)
    datasets.save(ss, sessions_path(a.system))
    tr, te = datasets.split(ss)
    rate = lambda x: sum(s.label for s in x) / len(x)
    print(
        f"{a.system}: {len(ss)} sessions, {sum(len(s.lines) for s in ss):,} lines; "
        f"train {len(tr)} ({rate(tr):.1%} anomalous), test {len(te)} ({rate(te):.1%})"
    )


def cmd_classical(a):
    tr, te = load_split(a.system)
    f = classical.Featurizer(a.system).fit(tr)
    Xtr, Xte = f.transform_all(te)
    ytr = np.array([s.label for s in tr])
    print(
        f"{f.n_train_templates} templates after the training period, {f.templates()} after test; "
        f"{f.new_template_rate:.1%} of test sessions contain a template first seen in the test period"
    )
    runs = {
        "pca": classical.pca_scores(Xtr, Xte),
        "iforest": classical.iforest_scores(Xtr, Xte),
        "logreg (supervised)": classical.logreg_scores(Xtr, ytr, Xte),
    }
    for name, (str_, ste) in runs.items():
        modes = {"best-F1 threshold (uses train labels)": classical.threshold_best_f1(str_, ytr)}
        if "supervised" not in name:
            modes["unsupervised (top 1%)"] = classical.threshold_unsupervised(str_, 0.99)
        else:
            modes = {"p >= 0.5": 0.5}
        for mode, t in modes.items():
            rows = [
                {"id": s.id, "label": s.label, "score": float(x), "pred": int(x >= t)}
                for s, x in zip(te, ste, strict=True)
            ]
            evaluate.write_preds(RES / "pred" / a.system / f"{name} · {mode}.jsonl", rows)
    # keep the Isolation Forest test scores for the hybrid step
    np.save(RES / "pred" / a.system / "iforest_test_scores.npy", runs["iforest"][1])
    print("classical done")


def cmd_llm(a):
    tr, te = load_split(a.system)
    te = subset(tr, a.subset) if a.split == "train" else subset(te, a.subset)
    shots = None
    if a.variant == "few":
        # 2 normal + 2 anomalous examples from the training period: the shortest once rendered (cheap to cache)
        by_len = sorted(tr, key=lambda s: len(llm.render(s)))
        shots = [s for s in by_len if s.label == 0][:2] + [s for s in by_len if s.label == 1][:2]
    tag = f"{a.model} {a.variant}-shot" + (f" (subset {a.subset})" if a.subset else "")
    if a.split == "train":
        tag = f"TRAIN {tag}"
        out = llm.run_batch(te, a.model, RES / "llm" / a.system / f"{tag}.jsonl", shots)
        print(f"{tag}: calibration run written to {out}")
        return
    out = llm.run_batch(te, a.model, RES / "llm" / a.system / f"{tag}.jsonl", shots)
    write_llm_preds(a.system, tag, out)


def write_llm_preds(system, tag, out):
    rows = []
    for r in map(json.loads, out.open()):
        v = r["verdict"] or {"anomalous": False, "confidence": 0.0}
        rows.append(
            {
                "id": r["id"],
                "label": r["label"],
                "score": float(v["confidence"]),
                "pred": int(v["anomalous"]),
                "cost": r["cost"],
                "failed": r["verdict"] is None,
            }
        )
    evaluate.write_preds(RES / "pred" / system / f"LLM {tag}.jsonl", rows)
    print(
        f"{tag}: {len(rows)} sessions, US${sum(r['cost'] for r in rows):.2f}, {sum(r['failed'] for r in rows)} unparsed"
    )


def cmd_calibrate(a):
    """Pick the confidence threshold that maximises F1 on a labelled sample of the *training* period, then apply
    it to the test-period predictions. Same rule the classical 'best-F1 threshold' rows use."""
    import numpy as np

    from .classical import threshold_best_f1

    cal = [json.loads(l) for l in (RES / "llm" / a.system / f"TRAIN {a.tag} (subset 1000).jsonl").open()]
    sc = np.array([(r["verdict"] or {"confidence": 0})["confidence"] for r in cal])
    y = np.array([r["label"] for r in cal])
    t = threshold_best_f1(sc, y)
    rows = evaluate.read_preds(RES / "pred" / a.system / f"LLM {a.tag}.jsonl")
    for r in rows:
        r["pred"] = int(r["score"] >= t)
    evaluate.write_preds(RES / "pred" / a.system / f"LLM {a.tag} · threshold calibrated on 1k train.jsonl", rows)
    print(f"{a.system} {a.tag}: threshold {t:.2f} from {len(cal)} training sessions ({int(y.sum())} anomalous)")


def cmd_ensemble(a):
    """Flag a session if EITHER detector flags it. Both inputs are label-free, so the ensemble is too."""
    d = RES / "pred" / a.system
    A = {r["id"]: r for r in evaluate.read_preds(d / f"{a.a}.jsonl")}
    B = {r["id"]: r for r in evaluate.read_preds(d / f"{a.b}.jsonl")}
    rows = [
        {
            "id": i,
            "label": r["label"],
            "score": max(r["score"], B[i]["score"]),
            "pred": int(r["pred"] or B[i]["pred"]),
            "cost": r.get("cost", 0.0) + B[i].get("cost", 0.0),
        }
        for i, r in A.items()
    ]
    evaluate.write_preds(d / f"ENSEMBLE {a.a} OR {a.b}.jsonl", rows)
    print(f"{a.system}: ensemble written ({sum(r['pred'] for r in rows)} flagged)")


def cmd_hybrid(a):
    """Isolation Forest (unsupervised) flags the top fraction; Claude confirms (and explains) only those."""
    _, te = load_split(a.system)
    scores = np.load(RES / "pred" / a.system / "iforest_test_scores.npy")
    k = max(1, int(len(te) * a.flag_top))
    flagged_idx = set(np.argsort(-scores)[:k].tolist())
    flagged = [s for i, s in enumerate(te) if i in flagged_idx]
    tag = f"hybrid iforest-top{a.flag_top:.0%} + {a.model}"
    out = llm.run_batch(flagged, a.model, RES / "llm" / a.system / f"{tag}.jsonl")
    verdict = {r["id"]: r for r in map(json.loads, out.open())}
    rows = []
    for i, s in enumerate(te):
        # Only sessions flagged in THIS run count: the results file can hold verdicts from an earlier run with a
        # different flagged set (it is resumable), and those must not turn into predictions here.
        v = verdict.get(s.id) if i in flagged_idx else None
        ok = bool(v and v["verdict"] and v["verdict"]["anomalous"])
        rows.append(
            {
                "id": s.id,
                "label": s.label,
                "score": float(scores[i]) * (1 + ok),
                "pred": int(ok),
                "cost": v["cost"] if v else 0.0,
                "failed": i in flagged_idx and (v is None or v["verdict"] is None),
            }
        )
    evaluate.write_preds(RES / "pred" / a.system / f"LLM {tag}.jsonl", rows)
    print(f"{tag}: Claude read {len(flagged)} of {len(te)} sessions, US${sum(r['cost'] for r in rows):.2f}")


def main():
    ap = argparse.ArgumentParser(prog="logsense")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--window", type=int, default=40)
    p = sp.add_parser("classical")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p = sp.add_parser("llm")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--variant", choices=["zero", "few"], default="zero")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--split", choices=["test", "train"], default="test")
    p = sp.add_parser("calibrate")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p.add_argument("--tag", required=True, help="e.g. 'claude-haiku-5-5 zero-shot'")
    p = sp.add_parser("ensemble")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p = sp.add_parser("hybrid")
    p.add_argument("--system", choices=["HDFS", "BGL"], required=True)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--flag-top", type=float, default=0.05)
    sp.add_parser("report")
    a = ap.parse_args()
    {
        "prepare": cmd_prepare,
        "classical": cmd_classical,
        "llm": cmd_llm,
        "hybrid": cmd_hybrid,
        "calibrate": cmd_calibrate,
        "ensemble": cmd_ensemble,
        "report": lambda _: print(report.build(RES)),
    }[a.cmd](a)


if __name__ == "__main__":
    main()
