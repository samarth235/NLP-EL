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
