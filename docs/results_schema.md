# Results file schema

Every evaluation writes into `results/<run_name>/`. Run names are `<arm>_seed<N>` for real runs (for example `grpo_seed0`, `base_seed0`). Proxy-model runs (`results/dev_tiny*/`) are gitignored and never reported.

## Shared header (local_val.json, apibank.json)

| Field | Type | Meaning |
|---|---|---|
| `run_name` | str | Folder name under `results/` |
| `model_id` | str | Hugging Face repo of the base model |
| `model_revision` | str or null | Pinned commit (null if `--model-id` overrode the config) |
| `adapter` | str or null | LoRA adapter path, null for the base model |
| `backend` | str | `vllm` or `transformers` |
| `max_new_tokens` | int | Generation limit (512 by default) |
| `decoding` | str | Always `greedy` |
| `n_items` | int | Items evaluated |
| `metrics` | object | See below |

## local_val.json

`metrics`:

| Field | Type | Meaning |
|---|---|---|
| `n` | int | Items |
| `format_rate` | float | Mean `R_format` (output parsed into the expected kind: calls or text) |
| `exact_match_rate` | float | Mean `R_binary` (calls equal to gold after normalization, order ignored; or a text answer when no call is expected) |
| `mean_reward` | float | Mean total reward `R_format + R_correct`, range [-3, 4] |
| `mean_correctness` | float | Mean `R_correct`, range [-3, 3] |
| `parse_rate` | float | Share of outputs that parsed at all |
| `parse_errors` | object | Count per parse error code (for example `truncated`, `malformed_json`) |
| `by_source` | object | The same rate fields per data source (`toolace`, `xlam`, `hammer`) |

`local_val_predictions.jsonl`: one row per item with `id`, `source`, `completion` (decoded with special tokens kept), `finished`, and every reward breakdown key (`total, format, correctness, binary, parsed, parse_error, n_pred_calls, n_gold_calls, name_score, raw_score, max_raw_score`).

## apibank.json

`metrics`:

| Field | Type | Meaning |
|---|---|---|
| `overall_acc` | float | Percent correct over all levels, ToolRL's soft match (any predicted call with the exact gold name and exactly equal parameters) |
| `normalized_overall_acc` | float | Same, with values compared after the reward's normalization |
| `levels` | object | `lv1`, `lv2`, `lv3`: `{n, acc, normalized_acc}` |
| `n` | int | Items |
| `skipped` | list | Items that could not be converted (`{id, reason}`); empty for the pinned data |

`apibank_predictions.jsonl`: `id`, `level`, `completion`, `parse_error`, `pred` (calls with original API names), `gold`, `correct`, `normalized_correct`.

## bfcl.json

| Field | Type | Meaning |
|---|---|---|
| `run_name`, `model_id`, `model_revision`, `adapter` | | As above |
| `server` | str | `vllm`, `fake` (wiring test only) or `none` |
| `bfcl_dir` | str | BFCL project root with raw results and score files for this run |
| `bfcl_version` | str | `bfcl-eval` package version |
| `categories` | list | Requested categories (default `single_turn`) |
| `limit` | int or null | Items per category when run on a subset (partial evaluation); null for a full run |
| `served_model` | str | Model name on the server (`base` or `adapter`) |
| `scores` | object | Per BFCL category: `{accuracy, correct_count, total_count}` from BFCL's score files |
| `bfcl_tables` | object | BFCL's own summary rows: `non_live` (from `data_non_live.csv`) and `live` (from `data_live.csv`), values as BFCL prints them (percent strings) |
| `inference_errors` | object | Per category: `{generated, inference_errors}`; a run with any error fails by default (`--max-error-rate 0`) |
| `overall` | object | `mean_category_accuracy` (unweighted over categories), `pooled_accuracy`, `n_items` |

Report BFCL's own numbers (`bfcl_tables`, `scores`) in the write-up; `overall` is a convenience summary.

## overlap.json (results/overlap.json)

`train_records`, `match` (rule), and per benchmark (`bfcl`, `apibank`): `items`, `overlap` (exact match on normalized function name plus normalized first user query), `query_only_overlap` (query alone, diagnostic), `hits` (list of `[benchmark item, train record id]`), `near_duplicates_jaccard_0.8` (diagnostic: `[benchmark item, closest train record id, token Jaccard]`).

## reward_check.json (results/reward_check.json)

Output of `make reward-check`: `gold_total`, `gold_not_max` (ids, must be empty), and per corruption type `{n, mean, share_below_gold, histogram}`.
