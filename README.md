# fin-nli-guardrail

A neuro-symbolic guardrail that checks claims in LLM-written financial text against
source documents. Each response is split into atomic claims, each claim is matched to
evidence sentences, and each claim gets two checks: a deterministic **symbolic engine**
for numbers, units, periods and direction, and a fine-tuned **DeBERTa-v3-small NLI**
model. The two verdicts are then combined into one: Entailed, Contradicted or Neutral.

```
response ──► decompose (spaCy + coref) ──► retrieve (BGE-small, top-2)
                                              │
                         ┌────────────────────┴───────────────────┐
                  symbolic engine                         NLI (DeBERTa-v3-small,
            numbers / units / periods /                     ONNX INT8 on CPU)
             direction / derivations
                         └────────────────────┬───────────────────┘
                                         fusion rule ──► per-claim verdict + reasons
```

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate   # 3.10+ works
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Reproduce

| Step | Command |
| --- | --- |
| Download datasets | `python -m src.data.download` |
| Build claim/evidence pairs | `python -m src.data.build_dataset` |
| Label-quality sample (100) | `python -m src.data.inspect_sample` (writes `data/processed/inspect_train_100.md`) |
| Unit tests | `pytest -q` |
| Symbolic engine alone | `python -m eval.eval_symbolic --split val --show-errors 10` |
| Retrieval recall@2 | `python -m eval.eval_retrieval --k 2` |
| Baselines (cosine, zero-shot NLI) | `python -m eval.run_baselines` |
| Train NLI (GPU recommended) | `python -m src.nli.train` or `notebooks/train_nli_colab.ipynb` |
| Export ONNX + INT8 | `python -m src.nli.export_onnx` |
| Test set + ablations | `python -m eval.evaluate --split test` |
| RAGTruth spans | `python -m eval.eval_ragtruth --limit 300 [--coref none] [--task Summary]` |
| HaluEval-QA | `python -m eval.eval_halueval --limit 1000` |
| CLI | `python -m src.pipeline.cli --response "..." --source filing.txt` |

Results are written to `eval/results/*.json`.

## Layout

```
config.py                 paths, seeds, model names, hyperparameters
src/data/                 download, QA→claim conversion, perturbations, dataset builder
src/symbolic/             number extraction/normalisation + consistency engine
src/decompose/            claim decomposer (spaCy clause split + coreference)
src/retrieve/             BGE-small dense retrieval with an embedding cache
src/nli/                  NLI training loop, inference wrapper (torch / ONNX), export + INT8
src/pipeline/             fusion rule, Guardrail.verify(), CLI
eval/                     metrics, baselines, ablations, RAGTruth, HaluEval, retrieval
tests/                    pytest suite (60+ hand-written symbolic cases)
notebooks/                Colab/Kaggle training notebook
```

## Dataset

`data/processed/{train,val,test}.jsonl` contains these fields: `claim`, `evidence`,
`label`, `perturbation_type`, `perturbation_subtype`, `doc_id`, `source`, `qid`.

* **Entailed**: each FinQA / TAT-QA question and answer is turned into a statement by
  rule-based templates (`src/data/claims.py`). The gold evidence (text plus linearised
  table rows) is the premise. FinQA's `answer` string sometimes disagrees with its own
  executed program, so the builder only uses the string when it matches `exe_ans`.
* **Contradicted**: five kinds of perturbation, balanced by always trying the
  least-used kind first:
  * negation: direction-word flip or inserted *not*
  * magnitude: ×10, ÷10, or a small ±8–35% shift
  * unit/scale: million↔billion, %↔bps
  * period: years swapped, the year replaced by another year in the evidence, ±1 year, quarter, YoY↔QoQ
  * entity: the table row (line item) swapped for another row of the same table, with that row added to the evidence so the claim is a real contradiction
* **Neutral**: a claim from another company's document (`other_doc`), or a claim from
  the same filing whose gold evidence is disjoint (`same_doc`, the harder case).
* The split is by **document** (80/10/10) and the builder asserts there is no
  train/test overlap.

## Fusion rule

The plan's rule is that a symbolic `inconsistent` overrides NLI. This is the
`--fusion strict` option, and on the test set it scores only 0.497 macro-F1. The default
`gated` rule works as follows:

* An *anchored* finding always overrides NLI. Anchored means the finding is tied to a
  specific evidence number: a scale/unit/×10 distortion, a value taken from the wrong
  year, a reversed change, or the wrong direction in the clause that holds the number.
* Any other inconsistency, such as a number that is not found or a year that is not
  mentioned, overrides NLI only when NLI does not say Neutral and NLI's P(Entailed) is
  below τ. τ = 0.85 was tuned on val (`python -m eval.tune_fusion`).

## Results so far (local run, 30 Nov 2026)

The NLI model in these results was trained **locally on a 12k-pair subsample for 2
epochs** (MPS). A full-data run on a GPU should improve the NLI numbers.

Test split: 5,370 pairs from 524 held-out documents. Metric is macro-F1.

| System | Macro-F1 | Notes |
| --- | --- | --- |
| Zero-shot NLI (`cross-encoder/nli-deberta-v3-small`) | 0.429 | baseline B |
| Cosine BGE-small, two thresholds tuned on val | 0.586 | baseline A |
| Symbolic only | 0.420 | |
| Fine-tuned NLI only (torch / ONNX FP32) | 0.753 | p50 24 / 22 ms per pair (bs=1) |
| Fine-tuned NLI only (ONNX INT8) | 0.722 | p50 10.6 ms; −3.1 pt from quantisation |
| **NLI + symbolic, gated fusion (FP32)** | **0.792** | |
| NLI + symbolic, gated fusion (INT8) | 0.776 | |
| NLI + symbolic, strong-only | 0.687 | |
| NLI + symbolic, strict (plan rule) | 0.497 | |

Per-type accuracy on test, NLI only → gated fusion (FP32):

| Type | NLI only | Gated fusion |
| --- | --- | --- |
| magnitude | 0.04 | 0.89 |
| period | 0.07 | 0.35 |
| unit/scale | 0.97 | 1.00 |
| negation | 0.84 | 0.90 |
| entity (row swap) | 0.28 | 0.36 |
| neutral | 0.92 | 0.89 |
| entailed | 0.93 | 0.78 |

The fall on entailed claims comes from symbolic false positives on complex arithmetic.

The symbolic engine catches exactly the numeric errors that NLI misses.

Symbolic engine alone, on val:

* recall on numeric perturbations: 0.76 (magnitude 0.92–0.95, unit/scale 0.97–0.98,
  period 0.3–0.5)
* false-positive rate on Entailed claims: 17%, of which 6% are strong findings
* latency: about 0.3 ms per claim

Retrieval (FinQA test, 300 claims): 80% of claims have a gold unit in the top-2, and
recall of gold units at 2 is 66%.

Out-of-domain results (sampled; these do not transfer well yet):

* **RAGTruth, 150 test responses.** Response-level P/R/F1 is 0.43 / 0.94 / 0.59.
  Character-level span P/R/F1 is 0.08 / 0.73 / 0.14. Coref has no measurable effect:
  span F1 is 0.140 with rule-based coref and 0.139 without. The guardrail over-flags,
  because paraphrased, multi-sentence evidence comes out as "Neutral".
* **HaluEval-QA, 500 items (1,000 pairs).** Hallucination F1 is 0.30 for fused versus
  0.19 for NLI only. Precision is 0.57, but recall is only 0.20.

The training pairs are short, financial and template-based, so they do not cover
open-domain paraphrase. Two fixes to try: add real negatives (RAGTruth train split,
MNLI/ANLI) to training, and tune the Neutral→flag decision on RAGTruth's dev data.

End-to-end latency on a warm pipeline was measured on an Apple-Silicon CPU with
4 threads and INT8 NLI, using a 6-claim response
(`eval/results/latency_*.json`). The total is about 139 ms per response, excluding
source indexing, which is cached per filing. That is about 23 ms per claim. Per stage:

| Stage | Time |
| --- | --- |
| decompose | 7 ms |
| retrieve | 39 ms |
| symbolic | 2 ms |
| NLI | 92 ms |

The target of under 100 ms is not met yet. The claims are already batched into one NLI
call. Next steps to try:

* cap the evidence at 128 tokens
* distil the model to deberta-v3-xsmall
* tune ONNX thread settings

## Known limitations

* Claims are produced by templates. Some read unnaturally ("The change in X between
  2019 and 2018 is 48 million").
* FinQA/TAT-QA gold labels contain noise, for example percentage changes computed in the
  wrong direction. Some symbolic "false positives" are really label errors.
* The period check is only as good as the year anchors in linearised tables. TAT-QA
  multi-row headers lose the year columns, so period swaps there are often missed.
* FastCoref 2.1.6 does not load under transformers 5 (`all_tied_weights_keys`). The
  decomposer falls back to a rule-based resolver; `--coref fastcoref` works with
  `transformers<4.45` in a separate environment.
* All latency figures are measured on the machine that produced the result files (see
  the `hardware` field in each result file).
