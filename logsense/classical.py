"""Classical baselines: Drain3 templates -> event-count vectors -> PCA / Isolation Forest / logistic regression.

Templates are mined online (as Drain runs in production): the parser sees the training period, then keeps
learning on the test period as lines arrive. No labels are involved, so this doesn't leak; templates that first
appear in the test period carry zero weight in any model fitted on the training period.
"""

import re

import numpy as np
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

# Strip the per-line header (timestamps, node ids, pids) so templates are about the message.
HEADERS = {
    "HDFS": re.compile(r"^\d{6} \d{6} \d+ \w+ [\w.$]+: "),
    "BGL": re.compile(r"^\d+ \S+ \S+ \S+ \S+ \S+ \S+ \S+ "),
}


MASKS = [
    (r"blk_-?\d+", "BLK"),
    (r"R\d\d-M\d-[\w:-]+", "NODE"),  # BGL node/location ids like R02-M1-N0-C:J12-U11
    (r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", "IP"),
    (r"0x[0-9a-fA-F]+|\b[0-9a-fA-F]{8,}\b", "HEX"),
    (r"(/[\w.-]+)+", "PATH"),
    (r"(?<![\w])[-+]?\d+(\.\d+)?(?![\w])", "NUM"),
]


def message(system: str, line: str) -> str:
    return HEADERS[system].sub("", line, count=1)


class Featurizer:
    def __init__(self, system: str):
        self.system = system
        cfg = TemplateMinerConfig()
        cfg.drain_sim_th = 0.5
        cfg.drain_depth = 4
        # Mask variable tokens so one message type = one template (the standard Loghub/Drain setup).
        cfg.masking_instructions = [MaskingInstruction(p, m) for p, m in MASKS]
        cfg.parametrize_numeric_tokens = True
        self.miner = TemplateMiner(config=cfg)
        self.vocab: dict[int, int] = {}

    def fit(self, sessions):
        self.train_ids = [self._ingest(s) for s in sessions]
        self.n_train_templates = len(self.miner.drain.clusters)
        return self

    def _ingest(self, s):
        """Online Drain, as deployed: every line updates the template tree (no labels involved)."""
        return [self.miner.add_log_message(message(self.system, line))["cluster_id"] for line in s.lines]

    def transform_all(self, test_sessions):
        """Feed the test period through the same online parser, then vectorise both splits over all templates.
        Templates first seen in the test period are zero in every training row: models can't use them, but
        new_template_rate reports how much the log changed."""
        test_ids = [self._ingest(s) for s in test_sessions]
        self.vocab = {c.cluster_id: i for i, c in enumerate(self.miner.drain.clusters)}
        vec = lambda ids_list: self._vectors(ids_list)
        known = {c for ids in self.train_ids for c in ids}
        self.new_template_rate = sum(any(c not in known for c in ids) for ids in test_ids) / max(1, len(test_ids))
        return vec(self.train_ids), vec(test_ids)

    def _vectors(self, ids_list):
        X = np.zeros((len(ids_list), len(self.vocab)), dtype=np.float32)
        for r, ids in enumerate(ids_list):
            for c in ids:
                X[r, self.vocab[c]] += 1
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
