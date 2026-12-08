# Replay components

## Modules

| Module | Responsibility | Dependencies | Core | Tests |
| --- | --- | --- | --- | --- |
| M1 | Decode observations and enforce wire bounds | — | `kilntrain/events/decode.py` | `tests/test_events.py`, `tests/test_wire.py` |
| M2 | Compute training receipts and model updates | M1 | `kilntrain/training/reduction.py` | `tests/test_measurements.py`, `tests/test_model.py`, `tests/test_training.py` |
| M3 | Maintain session scope and issue release decisions | M1, M2 | `kilntrain/runlog/session.py` | `tests/test_replay.py`, `tests/test_receipts.py` |
| M4 | Compare independent receipt streams | — | `kilntrain/audit/compare.py` | `tests/test_audit.py`, `tests/test_audit_streams.py` |

The command line reads or generates records and forwards them through the modules' public types. `run` and `audit` also accept Python file objects through their core functions, so they can be exercised without a service or a database.

## Boundary coverage

| Code | Boundary | Processing location | Regression test |
| --- | --- | --- | --- |
| TRAP-32 | An absent or inactive channel cannot contribute mass | `kilntrain/training/measurements.py` | `tests/test_measurements.py::TestMeasurement::test_channel_without_weight_returns_null_loss` |
| TRAP-46 | A zero update direction can coexist with a valid observation | `kilntrain/training/reduction.py` | `tests/test_training.py::TestTraining::test_zero_primary_preserves_auxiliary_signal` |
| TRAP-57 | Different sessions may use the same identifiers | `kilntrain/runlog/session.py` | `tests/test_replay.py::TestReplay::test_reused_session_names_have_separate_state` |
| TRAP-58 | The stream may end with observations pending | `kilntrain/runlog/session.py` | `tests/test_replay.py::TestReplay::test_pending_rows_block_end` |
| TRAP-60 | Signed measurements can cancel between large values | `kilntrain/training/measurements.py` | `tests/test_measurements.py::TestMeasurement::test_signed_moments_preserve_small_contribution` |
