"""Labelled log sessions from Loghub (https://zenodo.org/records/8196385, CC-BY-4.0).

A *session* is the unit that gets one label:
  HDFS  all lines mentioning one block id (labels: preprocessed/anomaly_label.csv)
  BGL   a window of consecutive lines; anomalous if any line carries an alert label

Leakage guard: BGL puts the label in the first token of every line ('-' = normal, else an alert category). It is
stripped before the text is stored, and tests/test_datasets.py checks that no stored line still starts with one.
Sessions are kept in log order; splits are chronological (train on the past, test on the future).
"""

import csv
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

BLK = re.compile(r"blk_-?\d+")


@dataclass
class Session:
    id: str
    system: str
    lines: list[str]
    label: int  # 1 = anomalous
    categories: list[str] = field(default_factory=list)  # BGL alert types present (for per-failure-type recall)
    order: int = 0  # position in the original log (for chronological splits)


def _find(raw: Path, name: str) -> Path:
    hits = sorted(raw.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {raw}")
    return hits[0]


def load_hdfs(raw: Path, n: int, seed: int = 0) -> list[Session]:
    """Random sample of n blocks at the natural anomaly rate (~2.9%), with all their lines."""
    labels = {}
    with _find(raw, "anomaly_label.csv").open() as f:
        for row in csv.DictReader(f):
            labels[row["BlockId"]] = int(row["Label"] == "Anomaly")
    pick = set(random.Random(seed).sample(sorted(labels), min(n, len(labels))))
    lines: dict[str, list[str]] = {b: [] for b in pick}
    first_seen: dict[str, int] = {}
    with _find(raw, "HDFS.log").open(errors="replace") as f:
        for i, line in enumerate(f):
            for b in set(BLK.findall(line)):
                if b in lines:
                    lines[b].append(line.rstrip("\n"))
                    first_seen.setdefault(b, i)
    return sorted(
        (Session(b, "HDFS", ls, labels[b], [], first_seen.get(b, 0)) for b, ls in lines.items() if ls),
        key=lambda s: s.order,
    )


def load_bgl(raw: Path, n: int, window: int = 40, seed: int = 0) -> list[Session]:
    """Random sample of n non-overlapping `window`-line windows (natural anomaly rate)."""
    path = _find(raw, "BGL.log")
    with path.open(errors="replace") as f:
        total = sum(1 for _ in f)
    n_windows = total // window
    pick = set(random.Random(seed).sample(range(n_windows), min(n, n_windows)))
    out, buf, cats = [], [], set()
    with path.open(errors="replace") as f:
        for i, line in enumerate(f):
            w = i // window
            if w in pick:
                tag, _, rest = line.rstrip("\n").partition(" ")
                buf.append(rest)  # label token stripped here
                if tag != "-":
                    cats.add(tag)
            if (i + 1) % window == 0:
                if w in pick:
                    out.append(Session(f"bgl-{w}", "BGL", buf, int(bool(cats)), sorted(cats), w))
                buf, cats = [], set()
    return out


def split(sessions: list[Session], train_frac: float = 0.5) -> tuple[list[Session], list[Session]]:
    s = sorted(sessions, key=lambda x: x.order)
    k = int(len(s) * train_frac)
    return s[:k], s[k:]


def save(sessions: list[Session], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for s in sessions:
            f.write(json.dumps(asdict(s)) + "\n")


def load(path: Path) -> list[Session]:
    return [Session(**json.loads(l)) for l in path.open()]
