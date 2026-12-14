"""Classical baselines: Drain3 templates -> event-count vectors -> PCA / Isolation Forest / logistic regression.

Templates are mined on the *training* sessions only; test lines that match no known template count as UNKNOWN
(a new template is itself a signal, and fitting on test text would leak).
"""

import re

import numpy as np
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

# Strip the per-line header (timestamps, node ids, pids) so templates are about the message.
HEADERS = {
    "HDFS": re.compile(r"^\d{6} \d{6} \d+ \w+ [\w.$]+: "),
    "BGL": re.compile(r"^\d+ \S+ \S+ \S+ \S+ \S+ \S+ \S+ "),
}


def message(system: str, line: str) -> str:
    return HEADERS[system].sub("", line, count=1)


class Featurizer:
    def __init__(self, system: str):
        self.system = system
        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = 0.5
        cfg.drain_depth = 4
        cfg.masking = []
        self.miner = TemplateMiner(config=cfg)
        self.vocab: dict[int, int] = {}

    def fit(self, sessions):
        for s in sessions:
            for line in s.lines:
                self.miner.add_log_message(message(self.system, line))
        self.vocab = {c.cluster_id: i for i, c in enumerate(self.miner.drain.clusters)}
        return self

    def transform(self, sessions) -> np.ndarray:
        X = np.zeros((len(sessions), len(self.vocab) + 1), dtype=np.float32)  # last column = UNKNOWN
        for r, s in enumerate(sessions):
            for line in s.lines:
                c = self.miner.match(message(self.system, line))
                X[r, self.vocab.get(c.cluster_id, len(self.vocab)) if c else len(self.vocab)] += 1
        return X

    def templates(self) -> int:
        return len(self.vocab)


def _tfidf(Xtr, Xte):
    df = (Xtr > 0).sum(0) + 1
    idf = np.log((len(Xtr) + 1) / df)
    t = lambda X: np.log1p(X) * idf
    return t(Xtr), t(Xte)


def pca_scores(Xtr, Xte, var=0.95):
    """Xu et al. (SOSP '09): project onto the residual subspace of the principal components; SPE = anomaly score."""
    A, B = _tfidf(Xtr, Xte)
    mu = A.mean(0)
    p = PCA(n_components=var, svd_solver="full").fit(A - mu)
    P = p.components_.T
    resid = lambda Z: (Z - mu) - (Z - mu) @ P @ P.T
    return (resid(A) ** 2).sum(1), (resid(B) ** 2).sum(1)


def iforest_scores(Xtr, Xte, seed=0):
    A, B = _tfidf(Xtr, Xte)
    m = IsolationForest(n_estimators=300, random_state=seed).fit(A)
    return -m.score_samples(A), -m.score_samples(B)


def logreg_scores(Xtr, ytr, Xte):
    A, B = _tfidf(Xtr, Xte)
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(A, ytr)
    return m.predict_proba(A)[:, 1], m.predict_proba(B)[:, 1]


def threshold_unsupervised(train_scores, q=0.99):
    """No labels: flag the top (1-q) of training scores as anomalous."""
    return float(np.quantile(train_scores, q))


def threshold_best_f1(train_scores, ytr):
    """Uses training labels: the threshold that maximises F1 on the training split (an optimistic setting)."""
    best, best_t = -1.0, float(np.median(train_scores))
    for t in np.unique(np.quantile(train_scores, np.linspace(0.5, 0.9995, 400))):
        pred = train_scores >= t
        tp = int((pred & (ytr == 1)).sum())
        if tp == 0:
            continue
        p, r = tp / pred.sum(), tp / max(1, (ytr == 1).sum())
        f = 2 * p * r / (p + r)
        if f > best:
            best, best_t = f, float(t)
    return best_t
