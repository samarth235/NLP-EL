# Testing the guardrail yourself

Everything in this folder is made up: Northwind Retail, Contoso Devices and Fabrikam Energy
are fictional companies. Each case is a **source document** (what is true) plus an **AI answer**
(what to check). The answers contain planted mistakes.

| File | Use it as |
| --- | --- |
| `1_source_annual_summary.txt` | Source for case 1: paste its text into the UI |
| `1_answer.txt` | Answer for case 1 |
| `2_source_income_statement.html` | Source for case 2: upload this file (it has a table) |
| `2_answer.txt` | Answer for case 2 |
| `3_source_quarterly_update.pdf` | Source for case 3: upload this file |
| `3_answer.txt` | Answer for case 3 |
| `3_source_quarterly_update.txt` | Plain-text copy of the PDF, so you can read it easily |
| `run_samples.py` | Runs all three cases through the API and prints the results |

## 1. One-time setup

Skip this if `.venv/` and `models/nli-onnx-int8/` already exist (they do on the machine this
was built on).

```bash
cd fin-nli-guardrail
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

The trained model is not in git. Either copy the `models/` folder from the original machine
or retrain it (see the main README, "Reproduce").

## 2. Start the server

```bash
cd fin-nli-guardrail
GUARDRAIL_ALLOW_ANONYMOUS=1 .venv/bin/uvicorn src.api.app:create_app --factory --port 8000
```

Wait for the `models loaded` log line (about 5 seconds). Leave this terminal open. Press
`Ctrl+C` in it to stop the server when you are done.

`GUARDRAIL_ALLOW_ANONYMOUS=1` means no API key is needed. To test with a key instead:

```bash
GUARDRAIL_API_KEYS=me:pick-any-long-secret .venv/bin/uvicorn src.api.app:create_app --factory --port 8000
```

The UI then asks for a key; type `pick-any-long-secret`.

## 3. Test in the browser

Open <http://localhost:8000>.

**Quick check:** click **Load example**, then **Check claims**.

**Case 1, pasted text**
1. On the **Paste text** tab, paste the contents of `1_source_annual_summary.txt`.
2. Paste the contents of `1_answer.txt` into **AI answer to check**, or click **Upload file** next to it
   (or drag the file onto the box). Answers can be .txt, .md, .pdf or .html.
3. Click **Check claims**.
4. Tick **Accept** on the suggested fixes, then click **Save decisions** and **Copy text**.

**Case 2, HTML upload.** Clear the pasted text box first (pasted text and uploaded files are
used together). Open the **Upload file** tab, choose `2_source_income_statement.html`, wait
for its chip to appear under the tabs, paste `2_answer.txt`, and click **Check claims**.

**Case 3, PDF upload.** Remove the previous chip with its **×**, upload
`3_source_quarterly_update.pdf`, paste `3_answer.txt`, and click **Check claims**.

## 4. What you should see

These are the results from the released INT8 model. Rows marked ✗ are real mistakes the
system makes today; they are kept so you can see its limits, not hidden.

### Case 1: Northwind (pasted text)

| Claim | Result | Suggested fix | Correct? |
| --- | --- | --- | --- |
| Net sales grew 7% to $8.6 billion in fiscal 2024 | Supported | | ✓ |
| Gross margin increased to 33.2% in fiscal 2024 | Contradicted | increased → decreased, 33.2% → 31.5% | ✓ |
| Operating income was $742 million in fiscal 2024 | Supported | | ✓ |
| Net income was $5.21 billion in fiscal 2024 | Contradicted | $5.21 billion → $521 million | ✓ |
| Diluted EPS were $3.18 in fiscal 2023 | Contradicted | 2023 → 2024 | ✓ |
| Opened 46 new stores during fiscal 2024 | Supported | | ✓ |
| Management expects sales to grow 10% next year | Unsupported | | ✓ |

### Case 2: Contoso (HTML with a table)

| Claim | Result | Suggested fix | Correct? |
| --- | --- | --- | --- |
| Revenue rose 12.4% in fiscal 2024 | Contradicted | | ✗ false alarm, the source says exactly this |
| R&D expense was $310 million in fiscal 2024 | Supported | | ✓ |
| Operating income was $412 billion in fiscal 2024 | Contradicted | none | ✓ flagged, but no fix offered |
| Net income was $301 million in fiscal 2023 | Contradicted | $301 million → $246 | ✓ flagged; ✗ fix drops "million" (table values are in millions) |
| Revenue decreased in fiscal 2024 | Uncertain | | ✗ should be Contradicted |

### Case 3: Fabrikam (PDF)

| Claim | Result | Suggested fix | Correct? |
| --- | --- | --- | --- |
| Q3 2024 revenue rose 4% to $1.9 billion | Supported | | ✓ |
| Adjusted EBITDA margin declined to 21% in Q3 2024 | Contradicted | declined → increased | ✓ flagged; ✗ fix is wrong, 21% is last year's figure (Q3 2024 was 24%) |
| Capital expenditures were $430 million in Q3 2024 | Supported | | ✓ |
| Total debt was reduced to $5.6 million | Contradicted | $5.6 million → $5.6 billion | ✓ |

This is why every fix needs a human to tick **Accept**: the case 3 margin fix would make the
answer wrong in a different way.

## 5. Run all three from the command line

With the server running, in a second terminal:

```bash
.venv/bin/python samples/run_samples.py
```

Add `--api-key YOUR_KEY` if the server was started with keys.

## 6. Call the API directly with curl

Verify only:

```bash
curl -s localhost:8000/v1/verify -H 'Content-Type: application/json' -d '{"response": "Net income was $5.21 billion in fiscal 2024.", "sources": [{"text": "Net income was $521 million in fiscal 2024."}]}'
```

Upload a file, then use its `source_id`:

```bash
curl -s localhost:8000/v1/sources/upload -F file=@samples/3_source_quarterly_update.pdf
```

```bash
curl -s localhost:8000/v1/repair -H 'Content-Type: application/json' -d '{"response": "Total debt was reduced to $5.6 million.", "source_ids": ["PASTE_SOURCE_ID_HERE"]}'
```

Health and metrics: <http://localhost:8000/health/ready> and <http://localhost:8000/metrics>.
Full reference: `docs/API.md`.

## 7. Real filings from SEC EDGAR (optional)

The SEC requires a contact in the User-Agent of every request. Start the server with your
own name and email:

```bash
SEC_USER_AGENT="Your Name your.email@example.com" GUARDRAIL_ALLOW_ANONYMOUS=1 .venv/bin/uvicorn src.api.app:create_app --factory --port 8000
```

Then use the **SEC EDGAR** tab with a ticker such as `AAPL` and form `10-K`. Write an answer
from numbers you can see in that filing (for example its total net sales) and change a few of
them to test.

## 8. Real filings from the FinQA test set

The model was trained on claims built from **FinQA** (real 10-K pages from S&P 500 companies)
and **TAT-QA** (real annual reports). `make_real_samples.py` turns held-out FinQA test pages,
which the model never saw, into the same source + answer format as the cases above:

```bash
.venv/bin/python samples/make_real_samples.py --n 10
```

This writes, for each page, into `samples/real/`:

* `<TICKER_YEAR_page_N>_source.txt`: the page as text, for pasting into the UI
* `<TICKER_YEAR_page_N>_source.html`: the same page with its table, for uploading
* `<TICKER_YEAR_page_N>_answer.txt`: an answer made of 2 true claims, up to 3 altered claims
  (magnitude, unit/scale, period, entity or negation) and 1 claim from a different filing
* `ANSWER_KEY.md`: the expected status of every claim

Use them in the browser exactly like cases 1 to 3 and compare with `ANSWER_KEY.md`. To score
many pages automatically (keep `--n` at 30 or below, or the server's 60 requests/minute rate
limit will stop it):

```bash
.venv/bin/python samples/make_real_samples.py --n 30 --run
```

Run on 30 pages (102 claims), the default settings scored 58–62% exact status matches:

| Kind of claim | What the guardrail said |
| --- | --- |
| Altered (should be Contradicted) | Contradicted 16 of 18 |
| From another filing (should be Unsupported) | Unsupported 28 of 30 |
| True (should be Supported) | Supported only 15–20 of 54; most of the rest were flagged Contradicted |

True claims are the weak spot on full pages. The claims are calculations ("the percentage
change in goodwill from 2016 to 2017 is 12.3%"). When the retriever does not return the exact
rows needed, the symbolic engine cannot reproduce the number and flags the claim
(`symbolic_weak_override` in the claim's Details), even when the NLI model says Entailed. In the
published test results each claim was paired with its gold evidence, so this retrieval step
was not tested there. Retrieving more evidence (`top_k` 4 instead of 2) helped slightly (true
claims supported 20 instead of 15) on this small sample.

### Change after this run

`WEAK_OVERRIDE_POLICY` in `config.py` is now `uncertain_if_entailed`. When the NLI model reads
a claim as true and only the "number not found or derivable" check fails, the claim is marked
**Uncertain** (for human review, no fix offered) instead of Contradicted. On 150 validation
pages (996 claims, `python -m eval.eval_fullpage --split val --grid`) this halved false alarms
on true claims (65% to 33%) while altered claims passed as Supported stayed at 6%; about a
third of true claims now go to review. On the 268 test pages (1,779 claims,
`eval/results/fullpage_test.json`) it holds: false alarms on true claims 34%, 29% go to
review, and 5% of altered claims pass as Supported. To rerun:

```bash
.venv/bin/python -m eval.eval_fullpage --split test --pages 268
```

Set `WEAK_OVERRIDE_POLICY = "contradicted"` to get the old behaviour back.

## 9. Automated tests

```bash
.venv/bin/python -m pytest -q
```

This includes the end-to-end tests that load the real model. Add `-m "not slow"` to skip them
for a quicker run.
