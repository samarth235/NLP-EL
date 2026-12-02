# Data card

## Sources (pinned)

Downloads come from fixed upstream commits and are checked against SHA-256 hashes
(`python -m src.data.download`). The full record, with every file hash, is in
`data/manifest.json`.

| Dataset | Upstream commit | Repository licence | Used for |
| --- | --- | --- | --- |
| FinQA ([czyssrs/FinQA](https://github.com/czyssrs/FinQA)) | `0f16e28` | MIT | claim construction (train / val / test) |
| TAT-QA ([NExTplusplus/TAT-QA](https://github.com/NExTplusplus/TAT-QA)) | `870accc` | MIT on GitHub; the authors' README states CC BY 4.0 for the data | claim construction (train / val / test) |
| RAGTruth ([ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth)) | `c103204` | MIT | evaluation only |
| HaluEval ([RUCAIBox/HaluEval](https://github.com/RUCAIBox/HaluEval)) | `b7253db` | MIT | evaluation only (QA subset) |
| FinBench-QA-Hallucination ([arXiv:2603.20252](https://arxiv.org/abs/2603.20252)) | not yet released | not stated | untouched external test set (`eval/eval_finbench.py`) |

The licences above are what each GitHub repository declares. They have not been
reviewed by counsel. Check them before redistributing derived data.

## Derived dataset: claim/evidence pairs

Built with `python -m src.data.build_dataset` (seed 42). The output is deterministic:
building with any `PYTHONHASHSEED` gives identical bytes.

* Rows: train 43,780 / val 5,434 / test 5,370, balanced across the three labels.
* Fields: `claim`, `evidence`, `label` (Entailed / Contradicted / Neutral),
  `perturbation_type`, `perturbation_subtype`, `doc_id`, `source`, `qid`.
* Split: by document, 80/10/10. The builder asserts that no document appears in two
  splits. A `qid` has its true claim, its perturbed claim and its neutral claim all in
  the same split.
* Entailed claims: template rewrites of FinQA / TAT-QA question–answer pairs. FinQA
  answers are used only when they agree with the executed program (`exe_ans`).
* Contradicted claims: five perturbation families: negation, magnitude, unit/scale,
  period and entity (row swap). Families are balanced by always trying the least-used
  one first.
* Neutral claims: a claim from another document, or a claim from the same document whose
  gold evidence does not overlap.

## Known issues

* Claims are template-generated and read unnaturally in places. There are no naturally
  occurring LLM statements in training.
* FinQA / TAT-QA gold labels contain errors (for example percentage changes computed in
  the wrong direction).
* In the current pairs, TAT-QA multi-row headers lost their year columns when tables were
  linearised, so some period perturbations cannot be detected from the evidence. The
  linearizer now merges stacked headers; rebuild with `python -m src.data.build_dataset`
  to get pairs with the years kept (this changes the data, so retrain afterwards).
* Exact duplicate check: no claim/evidence pair appears in two splits. Near-duplicates
  (the same template over sibling filings of one company) can occur across splits.
* Labels have not been double-annotated. `data/processed/inspect_train_100.md` is a
  100-example sample for manual review, which has not been done yet.
* The current builder produces a few rows that differ from the files used for the
  reported results (212 / 31 / 24 rows), because number extraction was fixed after the
  build. Both sets of hashes are in `data/manifest.json`.
