# Fine-Tuning Data

Working directories for the QLoRA pipeline. Keep generated datasets out of Git. Record the source sample, model, provider, script revision and split settings for each run.

## Layout

| Directory | Contents | Built by |
|---|---|---|
| `raw/` | The CFPB CSV sample (200K rows, ~190 MB). | `scripts/download_cfpb_data.py` |
| `processed/` | Intermediate parquet/csv after cleaning. | _(reserved — not currently populated)_ |
| `labeled/` | `gold_labels.jsonl` — teacher LLM classifications, one per complaint. | `fine_tuning/01_prepare_labels.py` |
| `formatted/` | `train.jsonl`, `val.jsonl`, `test.jsonl` — ChatML splits for the trainer. | `fine_tuning/02_format_training_data.py` |
| `audit/` | `distribution.json`, `audit_report.md`, `sample_for_review.csv` — label QA artifacts (distribution stats, leakage checks, stratified human-review sample). | `fine_tuning/audit_labels.py` |

## Regenerating

Follow the [data setup](../../README.md#local-setup) for the download and
admin-only bulk import. Review the candidate records and provider terms before
sending any narratives. The labeling script defaults to Bedrock. For a dedicated
credentials file see [local access and labeling](../../docs/deployment.md#local-access-and-labeling).
Provider calls may incur charges. Labeling is independent of running the demo.

For an authorized Groq labeling run, use the same provider and model identifier
for labeling, audit and formatting. With a migrated development database and
the Groq key available to the one-off container, a single-record example is:

```bash
docker compose run --rm --no-deps -e PYTHONPATH=/app api python /fine_tuning/01_prepare_labels.py --provider groq --model llama-3.3-70b-versatile --limit 1
```

After enough labels exist for review and splitting, run from the repository root:

```bash
source_id=groq:llama-3.3-70b-versatile
docker compose run --rm --no-deps -e PYTHONPATH=/app api python /fine_tuning/audit_labels.py --label-source "$source_id"
docker compose run --rm --no-deps -e PYTHONPATH=/app api python /fine_tuning/02_format_training_data.py --label-source "$source_id"
```

Review the [training guide](../../docs/fine_tuning_guide.md) for historical
experiments and evaluation limits.

## Why gitignored

- `raw/` — 190 MB CFPB CSV. Public data, fetchable on demand.
- `labeled/` — contains complaint narratives, which CFPB scrubs of PII but may not be perfectly clean. Treat as sensitive.
- `formatted/` — derivable from `labeled/` plus the formatting script.
- `models/` — fine-tuned adapter weights and merged GGUF artifacts. Multi-GB; lives on HF Hub / Drive.
- `audit/` — derivable from `labeled/` plus the audit script; the CSV sample contains narrative excerpts.
- `results/` (sibling to `data/`) — eval metrics, confusion matrix PNGs, prediction dumps. Re-creatable by re-running `04_evaluate.py`.
