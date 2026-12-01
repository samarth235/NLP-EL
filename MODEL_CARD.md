# Model card: fin-nli-guardrail NLI (DeBERTa-v3-small)

## Summary

| | |
| --- | --- |
| Task | 3-way NLI over (evidence, claim): Entailed / Contradicted / Neutral. The label order is fixed (`config.LABELS`). |
| Base model | `microsoft/deberta-v3-small` (MIT), about 142M parameters |
| Training | Stage 1: 1 epoch on 43,780 pairs, lr 2e-5, batch 16. Stage 2: 1 epoch on a 15,000-pair random subset of the same data, lr 1.5e-5, starting from stage 1. Seed 42, max length 256, AdamW, linear warmup 6%. |
| Hardware | Apple M-series laptop GPU (MPS) |
| Released artefacts | PyTorch FP32, ONNX FP32 (opset 17), ONNX INT8 (onnxruntime dynamic quantisation, QInt8 weights). Hashes are in `release/model_manifest.json`. |
| Calibration | Temperature scaling fitted on the val split (`release/calibration.json`): T = 1.40 for FP32, 1.12 for INT8 |
| Intended use | One component of the guardrail pipeline: checking short financial claims against retrieved filing evidence, fused with the symbolic engine. Decision support with human review. |
| Not intended for | Standalone fact-checking of open-domain text, legal or audit opinions, or automated decisions without review |

## Results

The test split has 5,370 pairs from 524 filings that were never seen in training. Numbers
come from `eval/results/eval_test.json`, with 95% bootstrap intervals.

| Variant | Macro-F1 | Contradiction recall | False alarms on true claims | p50 latency per pair (bs=1, 8 threads) |
| --- | --- | --- | --- | --- |
| NLI only, FP32 | 0.848 [0.838, 0.857] | 0.705 | 7.8% | 20 ms (ONNX) / 24 ms (torch) |
| NLI only, INT8 | 0.829 [0.820, 0.839] | 0.663 | 8.6% | 11 ms |
| NLI + symbolic, gated, FP32 | 0.849 [0.840, 0.858] | 0.862 | 21.4% | + about 0.3 ms symbolic |
| NLI + symbolic, gated, INT8 (deployed default) | 0.840 [0.830, 0.849] | 0.841 | 21.8% | |

### Per-perturbation accuracy (FP32)

| Type | NLI only | Gated fusion |
| --- | --- | --- |
| magnitude | 0.24 | 0.91 |
| unit/scale | 0.98 | 0.99 |
| period | 0.59 | 0.66 |
| negation | 0.89 | 0.93 |
| entity | 0.80 | 0.82 |
| neutral | 0.92 | 0.90 |
| entailed | 0.92 | 0.79 |

### Calibration (test, after temperature scaling)

* ECE 0.017 (FP32)
* ECE 0.017 (INT8)

## Limitations

* Training claims come from templates over FinQA / TAT-QA. Real LLM paraphrases are out of
  distribution: see the RAGTruth and HaluEval results in the README.
* On its own, the model almost never catches small numeric changes (about ±8–35%). The
  symbolic engine is required for those.
* INT8 quantisation costs about 2 macro-F1 points.
* One training seed only. Variance across seeds has not been measured.
* Gated fusion raises false alarms on true claims from 8% to 21%. Most of these come from
  arithmetic the symbolic engine cannot reproduce. Use the `uncertain` status and human
  review rather than blocking automatically.
