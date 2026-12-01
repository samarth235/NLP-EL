from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import config


def classification_metrics(gold: list[str], pred: list[str], labels=config.LABELS) -> dict:
    rep = classification_report(gold, pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "accuracy": float(np.mean([g == p for g, p in zip(gold, pred)])),
        "per_class": {l: {k: rep[l][k] for k in ("precision", "recall", "f1-score", "support")} for l in labels},
        "confusion_matrix": {"labels": list(labels), "matrix": confusion_matrix(gold, pred, labels=labels).tolist()},
    }


def per_type_accuracy(rows: list[dict], pred: list[str]) -> dict:
    acc = defaultdict(list)
    for r, p in zip(rows, pred):
        acc[r.get("perturbation_type", "none")].append(r["label"] == p)
        sub = r.get("perturbation_subtype")
        if sub and sub != "none":
            acc[f"{r['perturbation_type']}/{sub}"].append(r["label"] == p)
    return {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in sorted(acc.items())}


def latency_stats(ms: list[float]) -> dict:
    if not ms:
        return {}
    a = np.asarray(ms)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "n": len(a)}


def binary_metrics(gold_pos: list[bool], pred_pos: list[bool]) -> dict:
    g, p = np.asarray(gold_pos), np.asarray(pred_pos)
    tp = int((g & p).sum()); fp = int((~g & p).sum()); fn = int((g & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def bootstrap_ci(gold: list[str], pred: list[str], metric="macro_f1", n: int = 1000, seed: int = config.SEED,
                 labels=config.LABELS) -> dict:
    """95% percentile bootstrap interval over examples."""
    rng = np.random.default_rng(seed)
    g, p = np.asarray(gold), np.asarray(pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(g), len(g))
        if metric == "macro_f1":
            vals.append(f1_score(g[idx], p[idx], labels=labels, average="macro", zero_division=0))
        else:
            vals.append(float(np.mean(g[idx] == p[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"low": float(lo), "high": float(hi), "n_boot": n}


def calibration(gold: list[str], probs: np.ndarray, bins: int = 15, labels=config.LABELS) -> dict:
    """Expected calibration error (top-label), multi-class Brier score and NLL."""
    y = np.array([labels.index(g) for g in gold])
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            table.append({"bin": [float(lo), float(hi)], "n": int(m.sum()), "acc": float(correct[m].mean()),
                          "conf": float(conf[m].mean())})
    onehot = np.eye(len(labels))[y]
    return {"ece": float(ece), "brier": float(((probs - onehot) ** 2).sum(1).mean()),
            "nll": float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean()), "reliability": table}


def guardrail_rates(gold: list[str], pred: list[str]) -> dict:
    """Operational rates: contradiction recall, false alarms on true claims, neutral quality."""
    g, p = np.asarray(gold), np.asarray(pred)
    ent = g == "Entailed"
    return {
        "contradiction_recall": float((p[g == "Contradicted"] == "Contradicted").mean()) if (g == "Contradicted").any() else None,
        "entailed_false_alarm_rate": float((p[ent] != "Entailed").mean()) if ent.any() else None,
        "neutral_recall": float((p[g == "Neutral"] == "Neutral").mean()) if (g == "Neutral").any() else None,
        "flag_any_error_recall": float((p[~ent] != "Entailed").mean()) if (~ent).any() else None,
    }
