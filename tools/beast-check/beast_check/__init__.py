"""Beast check — lightweight benchmark/check harness for Project Beast.

Stdlib-only Python 3.11+. No model loading happens inside this package; it
orchestrates external binaries (llama-bench, llama-server, strata) and records
everything. See tools/beast-check/README.md.
"""

__version__ = "0.1.0"
SCHEMA_VERSION = 1