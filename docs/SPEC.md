# Replay protocol

Input uses one UTF-8 JSON object per line. Blank lines are accepted. Record length, including line terminator, is at most 16,384 bytes. Duplicate and unknown fields are rejected. Identifiers contain 1–80 printable characters. Vector entries, targets and thresholds are finite numbers within ±1,000,000. Inputs have up to 18 significant fractional decimal digits. Trailing zeros do not count. JSON booleans are invalid as numbers. The session sets vector width from 1 to 32.

| `op` | Required fields | Receipt |
| --- | --- | --- |
| `begin` | `session`, `weights`, `rate`, `momentum`, `aux_gain` | Opening model, version zero |
| `row` | `features`, `primary`, `auxiliary` | Observations await the next `step` |
| `step` | `id` | Current observations and resulting model |
| `score` | `id`, `features`, `threshold` | Prediction and `hold`/`release` on the committed model |
| `end` | None | Final model and session counters |

The `rate` is in `(0, 1]`, `momentum` in `[0, 1)`, and `aux_gain` in `[0, 4]`. A label is `null` or `[target, weight]`, with a nonnegative weight at most 1,000,000. A channel without positive weight has null loss and mass zero. With positive weight in either channel the step returns `applied` and increments `version`. With neither channel active it returns `empty`, reports a zero gradient and retains the model and velocity. `rows` includes all observations, including rows with no active label. `parcels` counts nonempty parcels within the step.

The committed numeric state uses 18 fractional decimal digits, rounded to nearest with ties to even. Each step returns the two channel losses on the pre-update model, the two channel masses, the applied gradient, and the committed `weights` and `velocity`. `score` reports the prediction at 12 fractional decimal digits, rounded to nearest with ties to even. It reports `hold` for a published reading at or above its threshold and `release` below. It reads the committed model even while observations await a step. IDs may repeat. Receipts follow input order and carry the 1-based session `sequence`, which distinguishes sessions even when their `session` strings match.

`end` requires that all rows have been submitted by `step`. A stream may have many sessions and each requires its own `begin` and `end`. `end.steps` includes empty steps. `end.scores` counts all queries. A malformed event or numeric overflow fails with status `2` and a JSON diagnostic with `error`, `line`, and `message`. An incomplete session at EOF has `line: null`. Previously emitted receipts describe events accepted before the failure.
