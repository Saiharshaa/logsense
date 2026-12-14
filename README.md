# logsense

**Can an LLM spot failures in system logs better than classical anomaly detection, and what does each one miss?**

A head-to-head on the two most-used labelled log datasets, both from [Loghub](https://zenodo.org/records/8196385)
(CC-BY-4.0):

* **HDFS:** 11M lines from a Hadoop cluster; each data block is one session, labelled normal or anomalous by the
  dataset authors.
* **BGL:** 4.7M lines of RAS logs from the Blue Gene/L supercomputer's Linux nodes, with every line labelled with an
  alert category by the system's administrators.

![F1 by method](results/f1.png)

## Setup (built to avoid the usual ways these comparisons cheat)

* **Chronological split.** Models train on the first half of the log and are tested on the second, as in
  deployment. Random splits leak future failure types into training; they are the main reason published log-anomaly
  scores look high.
* **No label leakage.** BGL stores each line's label as its first token. It is stripped before *any* model sees the
  text, and a test asserts that.
* **Natural anomaly rates.** Test sets keep their real base rates (HDFS 2.1%, BGL 7.2%), so precision reflects
  real on-call experience.
* **Same sessions for every method.** 20,000 sessions per dataset (10,000 test). Sonnet ran on a fixed 2,000-session
  subset, and every method is also scored on exactly that subset.

| Family | Methods |
|---|---|
| Classical | Online Drain3 template mining (variable tokens masked) → per-session event counts → **PCA** (Xu et al., SOSP '09), **Isolation Forest**, **logistic regression** (supervised, uses 10k training labels) |
| LLM | **Claude Haiku 5.5** zero-shot and few-shot (4 examples from the training period), **Claude Sonnet 5.5** zero-shot. Batches API, JSON-schema output: verdict, confidence, failure type, evidence line |
| Combined | **Hybrid:** Isolation Forest flags the top 5%, and Haiku reads only those. **Ensemble:** flag if Haiku *or* Isolation Forest flags it |

## Results

Full tables, including the 2,000-session subset comparison and recall by failure type, are in
[results/RESULTS.md](results/RESULTS.md).

**HDFS (test: 10,000 blocks, 213 anomalous)**

| Method | Precision | Recall | F1 | Labels needed | $ / 1M log lines |
|---|---:|---:|---:|---|---:|
| Isolation Forest (top 1%) | 1.00 | 0.33 | 0.50 | none | ~0 |
| Logistic regression | 0.76 | 0.88 | 0.81 | 10,000 | ~0 |
| Haiku zero-shot | 0.98 | 0.61 | 0.75 | none | 4.58 |
| Sonnet zero-shot (2k subset) | 0.84 | 0.64 | 0.73 | none | 91 |
| Haiku on IForest's top 5% only | 1.00 | 0.59 | 0.74 | none | **0.22** |
| **Haiku OR Isolation Forest** | **0.99** | **0.72** | **0.83** | **none** | 4.58 |

**BGL (test: 10,000 windows of 40 lines, 718 anomalous)**

| Method | Precision | Recall | F1 | Labels needed | $ / 1M log lines |
|---|---:|---:|---:|---|---:|
| PCA (top 1%) | 0.10 | 0.97 | 0.18 | none | ~0 |
| Logistic regression | 0.92 | 0.12 | 0.21 | 10,000 | ~0 |
| Haiku zero-shot | 0.11 | 1.00 | 0.20 | none | 2.11 |
| Haiku few-shot | 0.19 | 1.00 | 0.31 | 4 examples | 2.09 |
| Sonnet zero-shot (2k subset) | 0.17 | 1.00 | 0.29 | none | 41 |
| **Haiku, threshold calibrated on 1k training windows** | **0.43** | **0.65** | **0.52** | 1,000 | 2.11 |

### What it shows

**1. With no labels at all, Haiku plus an Isolation Forest beat a supervised model on HDFS:** F1 0.83 at 99%
precision, against 0.81 for logistic regression trained on 10,000 labelled sessions. The two catch different
failures:
* Haiku caught **129 of 129** anomalous blocks that contain a WARN/ERROR/exception line.
* **72 of the 84 it missed are entirely INFO-level.** The failure there is structural: for example, a DataNode
  appears in the block map without ever having received the block. Count-based models see that shape; a reader of
  messages doesn't.

**2. On BGL, the classical methods collapse under drift, and the LLM doesn't.** The failure types in the second
half of BGL's log differ from those in the first. Even the supervised model catches only 12% of test anomalies, and
the three most common alert types (APPSEV, KERNMNTF, KERNTERM) are nearly invisible to template counts (≤12%
recall). The calibrated Haiku catches **47% / 93% / 90%** of them. It reads what the messages *say*, which doesn't go
stale when new templates appear.

**3. An LLM's raw yes/no is badly calibrated on noisy logs, but its ranking is good.** On BGL, zero-shot Haiku
flags 63% of windows: the system's normal traffic is full of alarming-looking lines (corrected parity errors,
FATAL-severity noise admins don't treat as alerts). Its PR-AUC is still 0.45, twice the best classical method (0.22).
Setting the confidence threshold on 1,000 training-period windows takes F1 from 0.20 to 0.52. The same procedure
*hurt* on HDFS (0.75 → 0.31): 40 anomalies are too few to set a threshold, and the model's own verdict was already
precise. Calibrate when the base model over-alerts, and check that you have enough positives to do it.

**4. Bigger isn't better here, and filtering is nearly free.** Sonnet cost about 20× Haiku and matched it on BGL,
while being less precise on HDFS. Running Haiku only on the 5% of sessions an unsupervised model finds strangest kept
HDFS F1 at 0.74 for **US$0.22 per million lines** instead of US$4.58. On BGL the same filter fails (F1 0.12), because
the forest's top 5% misses most real failures. The cheap path only works where the classical model ranks well.

**Total API cost for every run in this repo: about US$10.**

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
# data: HDFS_v1.zip and BGL.zip from https://zenodo.org/records/8196385 unzipped under data/raw/
logsense prepare --system HDFS --n 20000
logsense classical --system HDFS
logsense llm --system HDFS --model claude-haiku-5-5 --variant zero           # Batches API, resumable
logsense llm --system HDFS --model claude-haiku-5-5 --variant zero --split train --subset 1000
logsense calibrate --system HDFS --tag "claude-haiku-5-5 zero-shot"
logsense hybrid --system HDFS --flag-top 0.05
logsense ensemble --system HDFS --a "LLM claude-haiku-5-5 zero-shot" --b "iforest · unsupervised (top 1%)"
logsense report && python scripts/plot.py
```

## Limitations

* One prompt per model; prompt sensitivity is untested.
* BGL windows are fixed at 40 lines. Time-based windows and other sizes change the base rate and the difficulty.
* The LLM may have seen these public datasets in training. Its errors (over-alerting on BGL noise, missing INFO-only
  HDFS failures) look like reading, not recall, but that can't be ruled out.
* Classical baselines are the standard loglizer-style set, not the newest deep models (DeepLog, LogBERT).
