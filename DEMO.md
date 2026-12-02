# Demo guide: run it locally and show it

A 10-minute walk-through for presenting the guardrail. Everything runs on the laptop.
Internet is needed only for the optional SEC EDGAR step.

## 1. What you need

| Item | Where it is | Notes |
| --- | --- | --- |
| Python 3.10+ (3.13 used) | `.venv/` in this folder | Already set up on the build laptop |
| spaCy English model | installed in `.venv` | `python -m spacy download en_core_web_sm` on a new machine |
| Trained NLI model (INT8 ONNX, 172 MB) | `models/nli-onnx-int8/` | **Not in git.** Copy the whole `models/` folder (or at least `nli-onnx-int8/`) to any other machine |
| Calibration and manifest | `release/` | In git |
| A browser | | Chrome or Safari |
| *Optional:* SEC contact string | `SEC_USER_AGENT` | Only for live EDGAR filings, e.g. `"Your Name your.email@example.com"` |

On a fresh machine:

```bash
cd fin-nli-guardrail
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock
.venv/bin/python -m spacy download en_core_web_sm
```

Then copy `models/` across from the build laptop.

## 2. Start it

```bash
cd fin-nli-guardrail
GUARDRAIL_ALLOW_ANONYMOUS=1 .venv/bin/uvicorn src.api.app:create_app --factory --port 8000
```

Wait for the `models loaded` line (a few seconds), then open <http://localhost:8000>.
Keep that terminal open; `Ctrl+C` stops the server.

With live EDGAR filings as well:

```bash
SEC_USER_AGENT="Your Name your.email@example.com" GUARDRAIL_ALLOW_ANONYMOUS=1 .venv/bin/uvicorn src.api.app:create_app --factory --port 8000
```

Check it before the demo: <http://localhost:8000/health/ready> should say ready.

## 3. Demo script

**1. The idea (1 min).** An LLM writes a financial answer. The guardrail splits it into
claims, finds evidence in the source filing, and checks every claim twice: a symbolic engine
(numbers, units, scale, years, direction) and a fine-tuned DeBERTa NLI model. Show the
diagram at the top of `README.md`.

**2. Built-in example (1 min).** Click **Load example**, then **Check claims**. Point at
the colour-coded answer, the per-claim status, the evidence quote and the reason
("Wrong direction: the source says the opposite").

**3. Planted mistakes and repair (2 min).** Paste `samples/1_source_annual_summary.txt` as the
source and `samples/1_answer.txt` as the answer (use **Upload file** next to the answer box, or drag
the file onto it, instead of copy-pasting). All 7 claims come out right: a billion vs
million error, a wrong year and a wrong direction are caught, and each has a suggested fix.
Tick **Accept** on a fix, then **Save decisions**: nothing changes without a person approving.

**4. A real 10-K page (2 min).** These are real SEC filing pages from the FinQA test split,
which the model never saw in training. Use:

* `samples/real/ALXN_2016_page_153_source.html` (Upload file tab) +
  `samples/real/ALXN_2016_page_153_answer.txt`
* `samples/real/MSI_2014_page_76_source.html` + `samples/real/MSI_2014_page_76_answer.txt`

Compare with `samples/real/ANSWER_KEY.md`. On ALXN, 4 of 5 claims match the key; the fifth
is sent to review ("uncertain") rather than passed or wrongly blocked.

**5. Live filing from SEC EDGAR (optional, 2 min).** Needs internet and `SEC_USER_AGENT`.
SEC EDGAR tab → ticker `AAPL`, form `10-K` → write a sentence using a number from the filing,
then change the number and check again.

**6. Results (2 min).** From `README.md` → Results:

* Test set, 5,370 pairs: macro-F1 0.849 (fused) vs 0.429 zero-shot NLI and 0.586 cosine
  similarity; contradiction recall 0.86.
* LLM-as-a-judge (Gemini) on 500 of the same pairs: see the README table.
* Whole filing pages: only 5% of altered claims pass as Supported.
* Latency about 80 ms per answer on a laptop CPU.

**7. Honest limits (1 min).** True claims that need a calculation on real pages often go to
review: on the 10 real pages, 17 of 32 claims match the key exactly, and most misses are true
claims marked uncertain. It is a review aid, not an auto-blocker. See
"Not done / limitations" in `README.md`.

Command-line alternative for step 4, scoring all 10 real pages at once (server running):

```bash
.venv/bin/python samples/make_real_samples.py --n 10 --run
```

## 4. Real datasets used

All of these are already downloaded in `data/raw/` (about 155 MB). They are public research
datasets; `python -m src.data.download` fetches them again from pinned commits and checks
their SHA-256 hashes.

| Dataset | What it is | Size | Used for |
| --- | --- | --- | --- |
| **FinQA** (`data/raw/finqa/`) | 8,281 real 10-K pages (text + tables) from S&P 500 companies, with expert Q&A | 99 MB | training/val/test pairs, full-page test, the 10 real demo pages |
| **TAT-QA** (`data/raw/tatqa/`) | 2,756 real annual-report tables + paragraphs with Q&A | 16 MB | training/val/test pairs |
| **RAGTruth** (`data/raw/ragtruth/`) | 17,790 LLM responses with human-marked hallucination spans | 35 MB | out-of-domain test |
| **HaluEval QA** (`data/raw/halueval/`) | 10,000 QA items with hallucinated answers | 6 MB | out-of-domain test |
| **SEC EDGAR** (live) | Any US company's filings, fetched on demand | | demo step 5 |

Built from FinQA + TAT-QA: claim–evidence pairs in `data/processed/` (val 5,434, test 5,370;
the full training set is 43,780 pairs per `data/processed/stats.json`, while the
`train.jsonl` on disk now has 15,000; rerun `python -m src.data.build_dataset` to restore
the full file). Licences and pinned versions are in `DATA_CARD.md`.
