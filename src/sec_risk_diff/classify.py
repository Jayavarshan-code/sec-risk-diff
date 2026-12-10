"""A small model of our own: is this paired risk really unchanged?

Logistic regression on the explainable measurements in features.py, written
in plain NumPy so there is nothing to install and every number can be
inspected. It answers one question per matched pair of risks: ``unchanged`` or
``modified``. It does not pair risks and it does not explain anything.

The point of building it is to measure whether learning beats the fixed
"98% identical" rule. The only fair test is leave-one-company-out: train on
two companies' labelled pairs and test on the third, so the model is never
scored on a company it has seen. ``evaluate_loco`` does that.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES

UNCHANGED = "unchanged"
MODIFIED = "modified"


@dataclass
class Model:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    threshold: float = 0.5
    names: tuple[str, ...] = tuple(FEATURE_NAMES)

    def probability_unchanged(self, x: np.ndarray) -> np.ndarray:
        z = ((np.atleast_2d(x) - self.mean) / self.std) @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict(self, x: np.ndarray) -> list[str]:
        return [UNCHANGED if p >= self.threshold else MODIFIED for p in self.probability_unchanged(x)]

    def explain(self) -> list[tuple[str, float]]:
        """Features by influence on 'unchanged' (standardised weights), strongest first."""
        return sorted(zip(self.names, map(float, self.weights)), key=lambda t: -abs(t[1]))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "names": list(self.names), "weights": self.weights.tolist(), "bias": self.bias,
            "mean": self.mean.tolist(), "std": self.std.tolist(), "threshold": self.threshold,
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Model":
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["names"] != FEATURE_NAMES:
            raise ValueError("the model was trained on different features than this code computes; retrain it")
        return cls(np.array(d["weights"]), d["bias"], np.array(d["mean"]), np.array(d["std"]), d["threshold"], tuple(d["names"]))


def train(X: np.ndarray, labels: list[str], *, l2: float = 1.0, iterations: int = 50) -> Model:
    """Class-balanced, L2-regularised logistic regression fitted by Newton's method.

    The model predicts the probability of 'unchanged', the rare class, so
    every row is weighted so both classes count equally.
    """
    X = np.asarray(X, dtype=float)
    y = np.array([1.0 if label == UNCHANGED else 0.0 for label in labels])
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("training needs examples of both unchanged and modified risks")
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    sample_w = np.where(y == 1, len(y) / (2 * n_pos), len(y) / (2 * n_neg))
    penalty = np.eye(Z.shape[1]) * l2
    penalty[-1, -1] = 0.0  # do not shrink the bias
    beta = np.zeros(Z.shape[1])
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ beta, -30, 30)))
        gradient = Z.T @ (sample_w * (p - y)) + penalty @ beta
        hessian = (Z.T * (sample_w * p * (1 - p))) @ Z + penalty + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return Model(beta[:-1], float(beta[-1]), mean, std)


@dataclass(frozen=True)
class Scores:
    n: int
    accuracy: float
    balanced_accuracy: float
    unchanged_precision: float | None  # of pairs called unchanged, how many truly were
    unchanged_recall: float | None  # of truly unchanged pairs, how many were found
    correct: int
    errors: list[str]


def score(truth: list[str], predicted: list[str], names: list[str]) -> Scores:
    tp = sum(t == p == UNCHANGED for t, p in zip(truth, predicted))
    fp = sum(t == MODIFIED and p == UNCHANGED for t, p in zip(truth, predicted))
    fn = sum(t == UNCHANGED and p == MODIFIED for t, p in zip(truth, predicted))
    tn = sum(t == p == MODIFIED for t, p in zip(truth, predicted))
    recall_u = tp / (tp + fn) if tp + fn else None
    recall_m = tn / (tn + fp) if tn + fp else None
    parts = [r for r in (recall_u, recall_m) if r is not None]
    return Scores(
        n=len(truth),
        accuracy=(tp + tn) / len(truth),
        balanced_accuracy=sum(parts) / len(parts),
        unchanged_precision=tp / (tp + fp) if tp + fp else None,
        unchanged_recall=recall_u,
        correct=tp + tn,
        errors=[f"{n} (truth {t}, got {p})" for n, t, p in zip(names, truth, predicted) if t != p],
    )


def evaluate_loco(X: np.ndarray, labels: list[str], groups: list[str], names: list[str], **train_kwargs) -> dict[str, Scores]:
    """Train on every group but one, predict that one; return scores per held-out
    group plus 'all' (every prediction pooled)."""
    X = np.asarray(X, dtype=float)
    predicted = [""] * len(labels)
    per_group: dict[str, Scores] = {}
    for g in sorted(set(groups)):
        test = [i for i, x in enumerate(groups) if x == g]
        train_idx = [i for i, x in enumerate(groups) if x != g]
        model = train(X[train_idx], [labels[i] for i in train_idx], **train_kwargs)
        for i, p in zip(test, model.predict(X[test])):
            predicted[i] = p
        per_group[g] = score([labels[i] for i in test], [predicted[i] for i in test], [names[i] for i in test])
    per_group["all"] = score(labels, predicted, names)
    return per_group


# ------------------------------------------------------- labelled data + baselines

def best_threshold(values: list[float], labels: list[str]) -> float:
    """The 'unchanged if value >= t' cutoff with the best balanced accuracy on the
    given pairs (ties go to the higher cutoff, the more cautious choice)."""
    best, best_t = -1.0, 1.0
    for t in sorted({*values, 1.0}):
        pred = [UNCHANGED if v >= t else MODIFIED for v in values]
        s = score(labels, pred, [""] * len(labels)).balanced_accuracy
        if s >= best:
            best, best_t = s, t
    return best_t


def evaluate_threshold_loco(values: list[float], labels: list[str], groups: list[str], names: list[str]) -> dict[str, Scores]:
    """A single cutoff re-tuned on the other groups each time: the fairest
    version of the 'fixed rule' to compare a learned model with."""
    predicted = [""] * len(labels)
    out: dict[str, Scores] = {}
    for g in sorted(set(groups)):
        test = [i for i, x in enumerate(groups) if x == g]
        tr = [i for i, x in enumerate(groups) if x != g]
        t = best_threshold([values[i] for i in tr], [labels[i] for i in tr])
        for i in test:
            predicted[i] = UNCHANGED if values[i] >= t else MODIFIED
        out[g] = score([labels[i] for i in test], [predicted[i] for i in test], [names[i] for i in test])
    out["all"] = score(labels, predicted, names)
    return out


def fixed_rule(values: list[float], labels: list[str], groups: list[str], names: list[str], cutoff: float) -> dict[str, Scores]:
    pred = [UNCHANGED if v >= cutoff else MODIFIED for v in values]
    out = {g: score([labels[i] for i, x in enumerate(groups) if x == g], [pred[i] for i, x in enumerate(groups) if x == g],
                    [names[i] for i, x in enumerate(groups) if x == g]) for g in sorted(set(groups))}
    out["all"] = score(labels, pred, names)
    return out


def load_labelled(key_path: Path, processed_dir: Path, group: str) -> list[dict]:
    """Every labelled pair in one answer key, with its features and the aligner's
    character-level similarity (what the fixed 98% rule looks at)."""
    from difflib import SequenceMatcher

    from .align import normalize
    from .features import pair_features

    key = json.loads(key_path.read_text(encoding="utf-8"))

    def risks(accession: str) -> list[dict]:
        found = sorted(processed_dir.glob(f"*/{accession}/risks.json"))
        if not found:
            raise FileNotFoundError(f"no risks.json for {accession}; run `fetch` first")
        return json.loads(found[0].read_text(encoding="utf-8"))["risks"]

    old, new = risks(key["old_accession"]), risks(key["new_accession"])
    rows = []
    for p in key["pairs"]:
        o, n = old[p["old"]], new[p["new"]]
        text_o, text_n = normalize(f"{o['heading']} {o['body']}"), normalize(f"{n['heading']} {n['body']}")
        rows.append({
            "group": group, "name": f"{group} old {p['old']} -> new {p['new']}", "label": p["label"],
            "confidence": p.get("confidence", "high"),
            "features": pair_features(o["heading"], o["body"], n["heading"], n["body"]),
            "char_ratio": SequenceMatcher(None, text_o, text_n, autojunk=False).ratio(),
        })
    return rows
