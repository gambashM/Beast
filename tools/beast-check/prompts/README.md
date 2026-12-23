# Prompt workloads (M1A correction pass)

Coding-oriented workloads for benchmark profiles. Sizes measured 2026-12-17
(word-count estimate; exact token counts require the model tokenizer — an M1B
task):

| File | ~words | ~tokens (est.) | Content |
|---|---:|---:|---|
| short-coding.txt | ~150 | ~200 | Single function-review task (3 small Python functions). |
| medium-coding.txt | ~600 | ~800 | KVStore PR review with severity-ordered patch list. |
| long-coding.txt | ~1 000 | ~1 300 | 13-unit code-review packet (generated deterministically by generate_long.py; regenerate with `python generate_long.py > long-coding.txt`). |

Usage rules:
- These files are **inputs**, not results. No benchmark has run against them.
- For llama-bench profiles, prompt length is controlled by `-p/-pg` (synthetic
  tokens); the files feed the future server/HTTP client profiles (M1B), where
  the client builds prompts at the config's `workload.target_tokens` from the
  file content (embedding/padding strategy is an M1B client decision).
- To lengthen the long tier, extend `generate_long.py`'s UNITS list; output is
  deterministic.
- Workload identity (file hash) is recorded in result envelopes by the M1B
  client so runs are comparable across engines.