# fin-nli-guardrail

A neuro-symbolic guardrail that checks LLM-written financial text against source
documents. It splits a response into atomic claims and finds evidence sentences or table
rows for each claim. Each claim then gets a verdict from two checks combined: a
deterministic **symbolic engine** (numbers, units, scale, periods, direction, simple
arithmetic) and a fine-tuned **DeBERTa-v3-small NLI** model. Contradicted claims can get
an **evidence-grounded repair**. Every repair is re-verified, and none is applied until a
person approves it.

```
response ─► decompose (spaCy + rule coref) ─► retrieve (BGE-small, top-2, citations)
                                                │
                       ┌────────────────────────┴───────────────────────┐
                symbolic engine                                NLI (DeBERTa-v3-small,
        numbers / units / periods / direction /                ONNX INT8, temperature-
              derivations / near-misses                        calibrated)
                       └────────────────────────┬───────────────────────┘
                                         gated fusion ─► verdict + status + reasons + evidence
                                                │
                                   repair (optional) ─► proposed edits, re-verified ─► human approval
```

**Status:** an advanced research prototype with a working local service, not a
certified product. What is measured, and what is not, is listed under
[Results](#results) and [Not done / limitations](#not-done--limitations).

## Quick start

```bash
python3.13 -m venv .venv && source .venv/bin/activate      # Python 3.10+ works
pip install -r requirements.lock                           # exact versions (or requirements.txt for ranges)
python -m spacy download en_core_web_sm
```

To get the models, either train them locally (below) or fetch a published release:

```bash
python -m src.models.fetch --repo <hf-repo> --revision <sha>
```

### Command line

```bash
python -m src.pipeline.cli --response-file examples/llm_summary.txt --source examples/source_10k_excerpt.txt
```

### API and review UI

```bash
GUARDRAIL_ALLOW_ANONYMOUS=1 uvicorn src.api.app:create_app --factory --port 8000
```

Then open http://localhost:8000 for the review UI, or http://localhost:8000/docs for the
API schema.

### Docker

```bash
cp .env.example .env        # set GUARDRAIL_API_KEYS
docker compose up -d --build
```

The fine-tuned models are mounted read-only from `./models`.

### Integration example

[`examples/integration_client.py`](examples/integration_client.py) shows how a RAG app
calls `/v1/repair` and decides whether to show the answer, show a corrected answer, or
send it for review.

## Reproduce

| Step | Command |
| --- | --- |
| Download data (pinned commits, SHA-256 checked) | `python -m src.data.download` |
| Build claim/evidence pairs | `python -m src.data.build_dataset` |
| Record / check data hashes | `python -m src.data.manifest [--check]` |
| Tests (unit, property, API) | `pytest -q -m "not slow"` |
| Integration tests with real models | `pytest -q -m slow` |
| Train NLI | `python -m src.nli.train [--limit 15000]` or `notebooks/train_nli_colab.ipynb` |
| Export ONNX + INT8 | `python -m src.nli.export_onnx` |
| Model manifest (hashes) | `python -m src.models.manifest [--check]` |
| Temperature calibration (val) | `python -m eval.calibrate` (and `--nli models/nli-onnx`) |
| Fusion τ (val, calibrated) | `python -m eval.tune_fusion` |
| Test set and ablations (CIs, calibration, rates) | `python -m eval.evaluate --split test` |
| Repair evaluation | `python -m eval.eval_repair` |
| Baselines: cosine, zero-shot NLI | `python -m eval.run_baselines` |
| Baseline: LLM-as-a-judge (sends data to an external API) | `python -m eval.run_llm_judge --provider gemini --limit 500 --allow-external-api` (key: `GEMINI_API_KEY` in `.env`), or `--provider anthropic` |
| Retrieval (dense / BM25 / hybrid) | `python -m eval.eval_retrieval --mode dense` |
| Symbolic engine alone | `python -m eval.eval_symbolic --split val` |
| Whole filing pages (as the service is used) | `python -m eval.eval_fullpage --split test --pages 268` |
| RAGTruth Neutral-flag threshold (dev = RAGTruth train slice) | `python -m eval.tune_ragtruth` |
| Review rule for NLI-vs-symbolic disagreement | `python -m eval.eval_review_rule` |
| RAGTruth / HaluEval | `python -m eval.eval_ragtruth --limit 150`, `python -m eval.eval_halueval --limit 500` |
| FinBench-QA-Hallucination (local copy) | `python -m eval.eval_finbench --file <path>` |
| Latency | `python -m eval.benchmark_latency --threads 4` |

All results are written to `eval/results/*.json`. Results from the earlier 12k-sample
model are kept in `eval/results/archive_12k_model/`.

## Layout

```
config.py            paths, seeds, model names, thresholds
src/data/            pinned download, QA→claim templates, perturbations, dataset builder, data manifest
src/symbolic/        number/period extraction and the consistency engine
src/decompose/       claim decomposer (spaCy clause split + coreference)
src/retrieve/        dense / BM25 / hybrid retrieval with citation offsets
src/nli/             NLI training, inference (torch / ONNX, temperature), export + INT8
src/pipeline/        fusion, Guardrail.verify() / repair(), CLI
src/repair/          evidence-grounded repair with re-verification
src/sources/         safe TXT/PDF/HTML parsing and the SEC EDGAR adapter
src/api/             FastAPI service, auth, rate limits, audit log, metrics, review UI
src/models/          model manifest and pinned fetch
eval/                metrics, baselines, ablations, calibration, repair, RAGTruth, HaluEval, FinBench, latency
tests/               unit, property/fuzz, API contract, sources, integration (slow)
docs/                API reference and operations runbook
```

Also see [MODEL_CARD.md](MODEL_CARD.md), [DATA_CARD.md](DATA_CARD.md),
[SECURITY.md](SECURITY.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## How it decides

### Fusion (`src/pipeline/fusion.py`)

The plan's rule, "symbolic inconsistent always overrides", is `--fusion strict`. It scores
only 0.547 macro-F1 on test because it over-flags. The default `gated` rule works as
follows:

* An **anchored** finding always overrides NLI. Anchored means it is tied to a specific
  evidence number: a scale, unit or ×10 distortion, a value taken from the wrong year, a
  reversed change, or the wrong direction in the clause that holds the number.
* Any other inconsistency, such as a number that is not found, overrides only if NLI does
  not say Neutral and NLI's calibrated P(Entailed) is below τ = 0.9. τ was tuned on the
  validation split.

The symbolic engine only ever overrides toward Contradicted. When the engine checks every
number in a claim (found, or calculated for the right years) but NLI says Contradicted,
NLI's verdict stands. That is how a correct calculated claim can be flagged: the model
cannot do arithmetic. An option sends such claims to review instead
(`REVIEW_NLI_CONTRADICTION_IF_VERIFIED` in `config.py`). It is **off**, because on the
test set (`python -m eval.eval_review_rule`) it fired on 366 pairs and only 44 were true
claims. The other 318 were real errors whose numbers are right but whose line item, period
or negation is wrong, which is exactly what NLI is there to catch. Limiting it to
lower-confidence NLI verdicts did not help: below every threshold tried, it still
downgraded more real errors than false alarms it removed.

### Claim status

| Status | Meaning |
| --- | --- |
| `supported` | the evidence supports the claim |
| `contradicted` | the evidence contradicts the claim |
| `unsupported` | the sources do not cover the claim |
| `uncertain` | the verdict rests on NLI alone, and its calibrated confidence is below 0.5 |
| `no_evidence` | retrieval found nothing relevant enough (threshold is off by default) |

### Repair (`src/repair/`)

Candidate edits are tried in this order:

1. Fix the year when the figure is reported for another year.
2. Replace a wrong number with the evidence value it distorts (scale/unit/×10
   near-miss, value from the wrong year, or the only plausible evidence value or
   derivation).
3. Fix the unit or scale word of a derived figure.
4. Remove an inserted "not".
5. Flip a direction word.

A candidate is accepted only if, on the same evidence, the symbolic engine finds every
number supported and the fused verdict is Entailed. Otherwise the claim is returned as
`needs_review`. Neutral claims are never "fixed". An optional Flan-T5-small fallback
passes the same gate plus a similarity check. Edits are mapped back to exact character
offsets in the original response, and the original text is never modified.

## Results

Measured 1 Dec 2026 on an Apple-Silicon laptop (macOS, Python 3.13, plugged in). Hardware
details are in each result file.

### Model and data

* **Training:** DeBERTa-v3-small trained for 1 epoch on all 43,780 training pairs, then
  1 epoch on a 15,000-pair subset. Val macro-F1 is 0.857.
* **Test split:** 5,370 pairs from 524 held-out filings (FinQA + TAT-QA, template
  claims, synthetic perturbations).

### Test set (`eval/results/eval_test.json`; 95% bootstrap CI)

| System | Macro-F1 | Contradiction recall | False alarms on true claims |
| --- | --- | --- | --- |
| Zero-shot NLI (`cross-encoder/nli-deberta-v3-small`) | 0.429 | | |
| Cosine BGE-small (thresholds tuned on val) | 0.586 | | |
| Symbolic engine only | 0.421 | | |
| Fine-tuned NLI, FP32 | 0.848 [0.838, 0.857] | 0.705 | 7.8% |
| Fine-tuned NLI, INT8 | 0.829 [0.820, 0.839] | 0.663 | 8.6% |
| **NLI + symbolic, gated, FP32** | **0.849 [0.840, 0.858]** | **0.862** | 21.4% |
| NLI + symbolic, gated, INT8 (service default) | 0.840 [0.830, 0.849] | 0.841 | 21.8% |
| NLI + symbolic, strong-only | 0.757 | | |
| NLI + symbolic, strict (plan rule) | 0.547 | | |
| LLM-as-a-judge | not run yet: needs an API key and consent to send data | | |

With the stronger NLI model, fusion no longer raises macro-F1 much. The
confidence intervals overlap. What it changes is which errors get caught:

* **Gains (FP32):**
  * magnitude errors: 0.24 → 0.91
  * period errors: 0.59 → 0.66
  * any error flagged: 0.83 → 0.92
* **Cost:** false alarms on true claims rise from 8% to 21%. This comes from arithmetic
  the symbolic engine cannot reproduce. That is why the service defaults to review
  rather than blocking.

### Calibration

* NLI ECE on test after temperature scaling: 0.017.
* Fitted temperatures: T = 1.40 (FP32) and 1.12 (INT8).

### Repair (`eval/results/repair_test.json`)

The test set has 1,778 perturbed claims, each with a known true version.

| Metric | Value |
| --- | --- |
| Flagged as Contradicted by the guardrail | 83.6% |
| Repair accepted (of flagged) | 37.4% (unit/scale 78%, negation 58%, magnitude 20%, period 8%, entity 0%) |
| Accepted repairs equal to the true claim | 95.5% |
| Accepted repairs containing an unsupported number | 0% |
| True claims wrongly edited (harmful edits) | 1.5% |
| Mean character similarity, original vs repaired | 0.97 |
| Added latency per flagged claim | 9 ms mean, 31 ms p95 |

### Latency (`eval/results/latency_nli-onnx-int8_onnx_t4.json`)

* **Setup:** warm pipeline, INT8, 4 threads, 6-claim response.
* **Mean: 80 ms per response (p95 80 ms).** That is about 13 ms per claim, excluding
  one-time source indexing.

| Stage | Time |
| --- | --- |
| decompose | 5 ms |
| retrieve | 16 ms |
| symbolic | 2 ms |
| NLI | 57 ms |

An earlier run on the same laptop under heavy load measured 139 ms mean / 175 ms p95.
Latency depends strongly on machine load, so measure on the target hardware. The model
load (cold start) takes 20–150 s. The service then runs one warm-up check (about 4 s: spaCy,
the embedding model and the ONNX session load on first use) before `/health/ready` reports
ready, so the first real request is as fast as later ones. A new source document is indexed
once (about 30 ms for a short text, about 110 ms for a 5,000-character filing page); later
checks against it reuse the index.

### Symbolic engine and retrieval

* **Symbolic engine alone (test):**
  * numeric-perturbation recall 0.73
  * false positives on true claims 16% (4.8% strong)
  * about 0.3 ms per claim
* **Retrieval (300 FinQA test claims, top-2):**

  | Mode | Any gold unit hit | Gold-unit recall |
  | --- | --- | --- |
  | dense (default) | 0.80 | 0.66 |
  | hybrid | 0.77 | 0.64 |
  | BM25 | 0.66 | 0.55 |

### Whole filing pages (`eval/results/fullpage_test.json`)

The test table above pairs each claim with its gold evidence. Here each claim is checked
against its whole FinQA page instead (retrieval top-2, dense), the way the service runs.
268 test pages, 1,779 claims (656 true, 656 altered, 467 true claims from other filings):

| Claim group | Result |
| --- | --- |
| True claims | 34% supported, 29% sent to review (uncertain), 34% false alarm |
| Altered claims | 70% caught, 24% sent to review, **5% passed as supported** |
| Claims from other filings | 93% marked unsupported |
| Altered claims caught, by type | unit/scale 100%, negation 90%, period 77%, magnitude 42%, entity 39% |

This confirms the validation result for `WEAK_OVERRIDE_POLICY = "uncertain_if_entailed"`
(false alarms on true claims 33% on val, 34% on test). Most remaining false alarms come
from retrieval missing the right row or from arithmetic the symbolic engine cannot redo.

### Out of domain

These benchmarks are sampled, and the guardrail does not transfer well to them yet.

| Benchmark | Result | Earlier 12k model |
| --- | --- | --- |
| **RAGTruth**, 150 test responses | response-level P/R/F1 0.42 / 0.92 / 0.57; character-span P/R/F1 0.07 / 0.68 / 0.13 | response F1 0.59, span F1 0.14 |
| **HaluEval-QA**, 500 items (1,000 pairs) | hallucination F1 0.36 fused vs 0.28 NLI only (P 0.70, R 0.24) | fused F1 0.30 |

The guardrail over-flags paraphrased, multi-sentence evidence as "unsupported", and it
misses open-domain hallucinations. Its training data is short, financial and
template-based. Likely fixes:

* add RAGTruth train/dev and MNLI/ANLI as marked supplemental training data
* ~~tune the Neutral→flag decision on RAGTruth dev data~~ tried, see below

**Neutral→flag threshold** (`eval/results/ragtruth_neutral_threshold.json`). A Neutral
claim is flagged only when P(Entailed) is below *t*. *t* was tuned on 300 responses from
the RAGTruth train split (dev F1 0.632 → 0.638 at *t* = 0.15) and checked on the same 150
test responses as above:

| *t* | Response P / R / F1 | Span P / R / F1 |
| --- | --- | --- |
| 1.0 (default, flag every Neutral) | 0.42 / 0.92 / 0.57 | 0.07 / 0.68 / 0.13 |
| 0.15 | 0.45 / 0.92 / 0.60 | 0.06 / 0.38 / 0.10 |

Response-level F1 rises a little but span F1 falls, and the dev gain is within noise, so
the default stays at 1.0. The setting exists (`NEUTRAL_FLAG_BELOW` in `config.py`,
`GUARDRAIL_NEUTRAL_FLAG_BELOW` for the service, `--neutral-flag-below` in
`eval.eval_ragtruth`). Most open-domain over-flagging comes from claims marked
uncertain, no-evidence or Contradicted, not from Neutral ones, so retraining on
open-domain data is the more likely fix.


* **Repository licence:** none chosen yet.
