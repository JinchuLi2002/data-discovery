# SAGE Partial Data Discovery Results

This document summarizes a partial audit run of the generic data discovery pipeline over the bundled SAGE hypotheses.

These results are included for readers as an execution snapshot. They are **not** final benchmark numbers, because the batch was interrupted by a repository/package rename while workers were still running.

## Run Context

- Source notebook: `notebooks/0506_b_sage_hypothesis_data_discovery_batch.ipynb`
- Split-repo hypothesis file: `data/hypotheses/sage_full_multi_path.json`
- Repository index label: `emory_bladder_phase1_index_e2e_v8`
- Discovery profile: `generic`
- Natural-language front end: LM-authored generic retrieval requirements and ARG
- Retrieval back end: deterministic ARG-vs-index support scoring and greedy selection

## Aggregate Counts

| Metric | Count |
|---|---:|
| Recorded rows | 118 |
| Completed runs | 99 |
| Error rows | 19 |
| Selected completed runs | 26 |
| Rejected completed runs | 73 |

Among completed runs, the selected rate was `26.3%`.

## Selection Semantics

`selected` means the greedy file set covered every required ARG target authored for the hypothesis.

`rejected` means the pipeline still retrieved partial evidence, but one or more required ARG targets remained unsatisfied.

## Error Categories

| Error category | Count | Interpretation |
|---|---:|---|
| schema_path_after_repo_rename | 17 | Late workers still referenced the pre-rename schema path after the split repo was renamed. These are engineering interruption artifacts, not retrieval failures. |
| lm_refusal_non_json | 1 | The LM returned a refusal-style non-JSON response instead of the required JSON object. |
| lm_invalid_or_truncated_json | 1 | The LM output was not parseable JSON, likely due to truncation or malformed completion. |

## Quantitative Snapshot

| Metric | Value |
|---|---:|
| Mean selected artifact count among completed runs | 4.20 |
| Mean unsatisfied target count among rejected runs | 2.01 |
| Mean total LM tokens among completed runs | 15606.6 |

## Included Machine-Readable Files

- `docs/sage_0506b_partial_results_summary.json`: aggregate summary plus compact per-row status records.
- `docs/sage_0506b_partial_results_rows.csv`: flat per-row status table.

The raw run directories and full support reports are intentionally not included because they are large run outputs and contain environment-specific paths.
