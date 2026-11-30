"""Export the fine-tuned NLI checkpoint to ONNX and apply INT8 dynamic quantization.

Uses torch.onnx.export + onnxruntime.quantization directly (no optimum dependency,
which lags behind transformers 5).

Usage: python -m src.nli.export_onnx [--ckpt models/nli-deberta-v3-small-fin]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config


class _Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


def export(ckpt: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32).eval()
    enc = tok(["Revenue was $5 million in 2022."], ["Revenue was $5M."], return_tensors="pt")
    path = out_dir / "model.onnx"
    torch.onnx.export(
        _Wrap(model), (enc["input_ids"], enc["attention_mask"]), str(path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    tok.save_pretrained(out_dir)
    model.config.save_pretrained(out_dir)
    return path


def quantize(src_dir: Path, out_dir: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name != "model.onnx":
            shutil.copy(f, out_dir / f.name)
    dst = out_dir / "model_quantized.onnx"
    quantize_dynamic(str(src_dir / "model.onnx"), str(dst), weight_type=QuantType.QInt8)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(config.NLI_CHECKPOINT_DIR))
    ap.add_argument("--fp32-out", default=str(config.NLI_ONNX_DIR))
    ap.add_argument("--int8-out", default=str(config.NLI_ONNX_INT8_DIR))
    args = ap.parse_args()
    p = export(Path(args.ckpt), Path(args.fp32_out))
    print("fp32 onnx:", p, f"{p.stat().st_size/1e6:.1f} MB")
    q = quantize(Path(args.fp32_out), Path(args.int8_out))
    print("int8 onnx:", q, f"{q.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
