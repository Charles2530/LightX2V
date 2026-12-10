These are historical H3 experiment/report helpers. They are retained for
provenance only and are excluded from the formal 5090 runner. Calibration,
smoke, and report-generation entry points are intentionally not exposed under
tools/h3_5090.

`.venv_h3_sla_incomplete` is an older partial environment and is not used by
formal runs; use the repository-local `.venv_h3_runtime` instead.

`test_h3_measurement_and_eval.py.txt` preserves an old regression test whose
`tools/h3_5090/request_measurement.py` dependency is missing from this checkout.
It is historical source, not part of the runnable test suite.
