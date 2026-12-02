"""Central configuration: paths, model names, seeds, hyperparameters.

Every script imports from here so that experiments are reproducible.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "eval" / "results"

for _d in (RAW_DIR, PROCESSED_DIR, CACHE_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42

# Labels (order matters: it is the class index used by the trained NLI model)
LABELS = ["Entailed", "Contradicted", "Neutral"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# Models
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
NLI_BASE_MODEL = "microsoft/deberta-v3-small"
ZERO_SHOT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
SPACY_MODEL = "en_core_web_sm"
REPAIR_MODEL = "google/flan-t5-small"  # optional neural fallback for repair

NLI_CHECKPOINT_DIR = MODELS_DIR / "nli-deberta-v3-small-fin"
NLI_ONNX_DIR = MODELS_DIR / "nli-onnx"
NLI_ONNX_INT8_DIR = MODELS_DIR / "nli-onnx-int8"

# NLI training hyperparameters (plan section 7)
TRAIN = {
    "lr": 2e-5,
    "batch_size": 32,
    "epochs": 4,
    "max_length": 256,
    "warmup_ratio": 0.06,
    "weight_decay": 0.01,
}

# Dataset construction
SPLIT_RATIOS = (0.8, 0.1, 0.1)
NEG_PER_POSITIVE = 1      # contradicted claims per true claim
NEUTRAL_PER_POSITIVE = 1  # neutral claims per true claim

# Retrieval
TOP_K = 2
RETRIEVAL_MODE = "dense"     # dense | bm25 | hybrid  (see eval/eval_retrieval.py)
# Claims whose best evidence has a dense cosine score below this are reported as
# "no_evidence" (0 disables). Set from the retrieval evaluation, not from test data.
MIN_EVIDENCE_SCORE = 0.0

# Calibration / abstention
CALIBRATION_FILE = ROOT / "release" / "calibration.json"   # temperature per model (fit on val)
# NLI-only verdicts with calibrated confidence below this become status "uncertain".
ABSTAIN_BELOW = 0.5

# Symbolic engine
REL_TOLERANCE = 0.005  # 0.5% relative tolerance for "same number"
# What to do when a claim number is neither found nor derivable from evidence.
#   "inconsistent"   -> flag it (high recall, more false positives)
#   "not_applicable" -> abstain and let NLI decide
UNMATCHED_POLICY = "inconsistent"

# Fusion: unanchored symbolic findings override NLI only when NLI's P(Entailed) < tau.
# Tuned on val with `python -m eval.tune_fusion` (1.0 = always override).
FUSION_TAU = 0.9
# What a weak (unanchored) symbolic override produces when it fires:
#   "contradicted"          -> flag the claim as contradicted
#   "uncertain_if_entailed" -> if NLI says Entailed, route to human review instead
WEAK_OVERRIDE_POLICY = "uncertain_if_entailed"
# The reverse disagreement: NLI says Contradicted, but the symbolic engine verified every
# number in the claim (found or derived from the evidence) for the right periods. The NLI
# model cannot do arithmetic, so this is usually a false alarm on a calculated figure.
# True -> status "uncertain" (human review, no automatic repair); False -> keep Contradicted.
# Off by default: on the test set it fired on 366 pairs, 318 of them real errors (wrong line
# item, period or negation with correct numbers) and only 44 true claims
# (python -m eval.eval_review_rule; eval/results/review_rule_test.json).
REVIEW_NLI_CONTRADICTION_IF_VERIFIED = False
# A Neutral ("unsupported") claim is flagged only when P(Entailed) is below this value.
# 1.0 flags every Neutral claim (the financial default). For open-domain text, where the
# model over-flags paraphrases, a lower value was tuned on a RAGTruth dev slice:
# python -m eval.tune_ragtruth (eval/results/ragtruth_neutral_threshold.json).
NEUTRAL_FLAG_BELOW = 1.0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def best_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
