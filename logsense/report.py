"""results/pred/<system>/*.jsonl -> results/RESULTS.md. Methods that ran on a subset are compared on that subset."""

import math
from pathlib import Path

from . import datasets, evaluate


def _row(name, m):
    f = lambda x: "–" if isinstance(x, float) and math.isnan(x) else f"{x:.2f}"
    return (
        f"| {name} | {m['n']:,} | {f(m['precision'])} | {f(m['recall'])} | **{f(m['f1'])}** | {f(m['pr_auc'])} | "
        f"{m['tp']}/{m['fp']}/{m['fn']} | " + (f"${m['usd_per_million_lines']:.2f}" if m["cost_usd"] else "~$0") + " |"
    )


HEAD = [
    "| Method | Sessions | Precision | Recall | F1 | PR-AUC | TP/FP/FN | $ per 1M lines |",
    "|---|---:|---:|---:|---:|---:|---|---:|",
]


def build(res: Path) -> str:
    out = ["# Results", ""]
    for sysdir in sorted((res / "pred").glob("*")):
        system = sysdir.name
        sessions = {s.id: s for s in datasets.load(Path("data") / f"{system.lower()}_sessions.jsonl")}
        preds = {p.stem: evaluate.read_preds(p) for p in sorted(sysdir.glob("*.jsonl"))}
        full = max(len(v) for v in preds.values())
        out += [f"## {system}", "", "### Full test split", ""] + HEAD
        summaries = {}
        for name, rows in sorted(preds.items()):
            if len(rows) != full:
                continue
            m = evaluate.summarize(rows, sessions, sum(r.get("cost", 0.0) for r in rows))
            summaries[name] = m
            out.append(_row(name, m))
        subs = {n: r for n, r in preds.items() if len(r) != full}
        for name, rows in subs.items():
            ids = {r["id"] for r in rows}
            out += ["", f"### Same {len(ids):,}-session subset as `{name}`", ""] + HEAD
            for other, orows in sorted(preds.items()):
                part = [r for r in orows if r["id"] in ids]
                if len(part) == len(ids):
                    cost = sum(r.get("cost", 0.0) for r in part)
                    out.append(_row(other, evaluate.summarize(part, sessions, cost)))
        counts = next(iter(summaries.values()))["recall_by_category"] if summaries else {}
        cats = sorted((c for c, (_, n) in counts.items() if n >= 20), key=lambda c: -counts[c][1])
        if cats:
            out += [
                "",
                "### Recall by failure type (types with >= 20 test sessions)",
                "",
                "| Method | "
                + " | ".join(f"{c} (n={next(iter(summaries.values()))['recall_by_category'][c][1]})" for c in cats)
                + " |",
                "|---|" + "---:|" * len(cats),
            ]
            for name, m in summaries.items():
                out.append(f"| {name} | " + " | ".join(f"{m['recall_by_category'][c][0]:.0%}" for c in cats) + " |")
        out.append("")
    text = "\n".join(out) + "\n"
    (res / "RESULTS.md").write_text(text)
    return text
