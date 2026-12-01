"""NLI inference wrapper with PyTorch and ONNX Runtime backends.

All backends return probabilities in our label order: config.LABELS
(Entailed, Contradicted, Neutral). Off-the-shelf MNLI models are re-mapped via their
id2label (entailment/contradiction/neutral).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import config

_NAME_MAP = {
    "entailment": "Entailed", "entailed": "Entailed",
    "contradiction": "Contradicted", "contradicted": "Contradicted",
    "neutral": "Neutral",
}


def _label_perm(id2label: dict) -> list[int]:
    """perm[i] = model output column holding our label i."""
    names = {int(k): _NAME_MAP.get(str(v).lower(), str(v)) for k, v in id2label.items()}
    inv = {v: k for k, v in names.items()}
    if set(inv) >= set(config.LABELS):
        return [inv[l] for l in config.LABELS]
    return list(range(len(config.LABELS)))  # LABEL_0.. -> assume our order


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class NLIModel:
    """backend: 'torch' (any HF checkpoint dir / hub id) or 'onnx' (dir with model.onnx)."""

    def __init__(self, path: str | Path, backend: str = "torch", device: str = "cpu",
                 max_length: int = config.TRAIN["max_length"], threads: int | None = None):
        from transformers import AutoConfig, AutoTokenizer

        self.path, self.backend, self.device, self.max_length = str(path), backend, device, max_length
        self.temperature = 1.0  # set from release/calibration.json by the pipeline
        self.tok = AutoTokenizer.from_pretrained(self.path)
        cfg = AutoConfig.from_pretrained(self.path)
        self.perm = _label_perm(cfg.id2label)
        if backend == "torch":
            import torch
            from transformers import AutoModelForSequenceClassification

            if threads:
                torch.set_num_threads(threads)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.path, dtype=torch.float32).to(device).eval()
        elif backend == "onnx":
            import onnxruntime as ort

            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            onnx_file = next(p for p in (Path(self.path) / "model_quantized.onnx", Path(self.path) / "model.onnx") if p.exists())
            self.sess = ort.InferenceSession(str(onnx_file), so, providers=["CPUExecutionProvider"])
            self.input_names = {i.name for i in self.sess.get_inputs()}
        else:
            raise ValueError(backend)

    def logits(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> np.ndarray:
        """Raw logits in our label order (used to fit the temperature)."""
        t, self.temperature = self.temperature, 1.0
        try:
            p = self.predict_proba(premises, hypotheses, batch_size)
        finally:
            self.temperature = t
        return np.log(np.clip(p, 1e-12, 1.0))  # log-softmax: same argmax and same calibration fit

    def predict_proba(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(premises), batch_size):
            p, h = premises[i: i + batch_size], hypotheses[i: i + batch_size]
            if self.backend == "torch":
                import torch

                enc = self.tok(p, h, truncation="only_first", max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    logits = self.model(**enc).logits.float().cpu().numpy()
            else:
                enc = self.tok(p, h, truncation="only_first", max_length=self.max_length,
                               padding=True, return_tensors="np")
                feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self.input_names}
                logits = self.sess.run(None, feeds)[0]
            out.append(_softmax(logits / self.temperature)[:, self.perm])
        return np.concatenate(out) if out else np.zeros((0, 3))

    def predict(self, premises: list[str], hypotheses: list[str], batch_size: int = 16) -> list[str]:
        probs = self.predict_proba(premises, hypotheses, batch_size)
        return [config.LABELS[i] for i in probs.argmax(-1)]
