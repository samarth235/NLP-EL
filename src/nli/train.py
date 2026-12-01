"""Fine-tune DeBERTa-v3-small for 3-way claim verification (premise=evidence, hypothesis=claim).

Plain PyTorch loop (works on CUDA / MPS / CPU). Keeps the checkpoint with the best
validation macro-F1 and logs per-epoch metrics + per-perturbation accuracy.

Usage:
    python -m src.nli.train                       # full run (use a GPU: Colab/Kaggle)
    python -m src.nli.train --limit 2000 --epochs 1   # smoke test
    python -m src.nli.train --hard-neg-weight 2.0     # up-weight Contradicted examples
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from eval.metrics import classification_metrics, per_type_accuracy
from src.common.io import read_jsonl, write_json


def make_loader(rows, tok, bs, max_len, shuffle, pad_multiple=64):
    # Pad to a few fixed lengths: MPS (and XLA) recompile kernels for every new shape,
    # which makes fully dynamic padding ~10x slower on Apple Silicon.
    def collate(batch):
        enc = tok([r["evidence"] for r in batch], [r["claim"] for r in batch], truncation="only_first",
                  max_length=max_len, padding=True, pad_to_multiple_of=pad_multiple, return_tensors="pt")
        enc["labels"] = torch.tensor([config.LABEL2ID[r["label"]] for r in batch])
        enc["weights"] = torch.tensor([r.get("_w", 1.0) for r in batch], dtype=torch.float)
        return enc
    return DataLoader(rows, batch_size=bs, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k not in ("labels", "weights")}
        preds += model(**b).logits.argmax(-1).tolist()
    return [config.LABELS[p] for p in preds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.NLI_BASE_MODEL)
    ap.add_argument("--out", default=str(config.NLI_CHECKPOINT_DIR))
    ap.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    ap.add_argument("--lr", type=float, default=config.TRAIN["lr"])
    ap.add_argument("--bs", type=int, default=config.TRAIN["batch_size"])
    ap.add_argument("--max-length", type=int, default=config.TRAIN["max_length"])
    ap.add_argument("--limit", type=int, default=None, help="subsample train (smoke tests)")
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--hard-neg-weight", type=float, default=1.0,
                    help="loss weight for Contradicted examples (hard negatives)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--device", default=config.best_device())
    ap.add_argument("--pad-multiple", type=int, default=64)
    ap.add_argument("--results-name", default="nli_training.json",
                    help="file name under eval/results for the training history")
    args = ap.parse_args()

    config.set_seed()
    rng = random.Random(config.SEED)
    train = read_jsonl(config.PROCESSED_DIR / "train.jsonl")
    val = read_jsonl(config.PROCESSED_DIR / "val.jsonl")
    if args.limit:
        rng.shuffle(train); train = train[: args.limit]
    if args.val_limit:
        val = val[: args.val_limit]
    for r in train:
        r["_w"] = args.hard_neg_weight if r["label"] == "Contradicted" else 1.0

    device = args.device
    print(f"device={device} train={len(train)} val={len(val)}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=config.ID2LABEL, label2id=config.LABEL2ID,
        ignore_mismatched_sizes=True, dtype=torch.float32,
    ).to(device)

    tl = make_loader(train, tok, args.bs, args.max_length, True, args.pad_multiple)
    vl = make_loader(val, tok, args.bs * 2, args.max_length, False, args.pad_multiple)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.TRAIN["weight_decay"])
    steps = math.ceil(len(tl) / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(steps * config.TRAIN["warmup_ratio"]), steps)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for i, b in enumerate(tl):
            labels, w = b.pop("labels").to(device), b.pop("weights").to(device)
            b = {k: v.to(device) for k, v in b.items()}
            logits = model(**b).logits
            loss = (loss_fn(logits, labels) * w).sum() / w.sum()
            (loss / args.grad_accum).backward()
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(tl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item(); n += 1
            if i % 100 == 0:
                print(f"ep{ep} step {i}/{len(tl)} loss {tot/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        pred = evaluate(model, vl, device)
        m = classification_metrics([r["label"] for r in val], pred)
        m["per_type"] = per_type_accuracy(val, pred)
        m["epoch"], m["train_loss"] = ep, tot / max(n, 1)
        history.append(m)
        print(f"epoch {ep}: val macro-F1 {m['macro_f1']:.4f} acc {m['accuracy']:.4f}")
        print(json.dumps({k: round(v['acc'], 3) for k, v in m["per_type"].items()}))
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            model.save_pretrained(args.out); tok.save_pretrained(args.out)
            print(f"  saved best -> {args.out}")
        # write history after every epoch so an interrupted run keeps its results
        write_json({"args": vars(args), "best_val_macro_f1": best, "history": history},
                   config.RESULTS_DIR / args.results_name)


if __name__ == "__main__":
    main()
