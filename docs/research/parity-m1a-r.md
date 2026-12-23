# M1A-R parity: Python (77 tests) → Rust (88 tests)

Functional-parity evidence for the beast-check migration (ADR-0002). Two axes:

1. **Test-scenario mapping** — every one of the 77 Python test scenarios has a
   Rust counterpart (same module, same scenario, renamed per Rust test-naming
   conventions). Rust adds 11 scenarios not present in Python (see table below).
2. **Output parity** — `tools/beast-check/parity_harness.py` runs both
   implementations on identical fixtures and compares normalized JSON:
   **8/8 checks pass** (metrics-schema, validate-config, verify-models,
   verify-models-incomplete, run-dry-plan, run-fake-engine, models, discover).

Exact counts from `cargo test --locked` (2026-12-17, post acceptance-corrections):

| Target | Tests | Result |
|---|---:|---|
| `unittests src/lib.rs` | 78 | ok |
| `unittests src/main.rs` | 0 | ok |
| `tests/cli_e2e.rs` | 10 | ok |
| **Total** | **88** | **0 failed** |

Lib breakdown by module (from `cargo test -- --list`): cancel 3, config 12,
discovery 6, engines 2, inventory 4, metrics 2, models 13, parsers 11,
preflight 10, report 6, runner 7, sha256 2.

Mapping arithmetic: the 77 Python scenarios are covered by **76 distinct Rust
tests** (two Python CLI scenarios, `test_cli.test_validate_repo_configs` and
`test_config.test_repo_configs_valid`, map to the same Rust test
`config::tests::repo_configs_valid`). The remaining **12 Rust tests are
additions** beyond the Python suite: cancel 3 (`token_flags`,
`global_singleton`, `handler_installs_once`), runner 2 (`cancellation_
terminates_records_and_preserves_logs`, `cancellation_kills_descendant_tree`),
sha256 2 (NIST vectors + file parity), metrics 2 (schema counts, sorted
names), engines 2 (parse-error capture, unknown-engine rejection), inventory 1
(`civil_dates`). 76 + 12 = 88. No counts inflated.

Raw test lists: `py-tests.txt`, `rs-tests.txt` (same directory).

## Scenario mapping (Python id → Rust id)

| Python (tools/beast-check/tests/) | Rust (crates/beast-check/) |
|---|---|
| test_cli.test_compare_cli | tests/cli_e2e.rs `compare_cmd_cli` |
| test_cli.test_discover | cli_e2e `discover_cmd` |
| test_cli.test_dry_run_plans_without_executing | cli_e2e `dry_run_plans_without_executing` |
| test_cli.test_metrics_schema | cli_e2e `metrics_schema_cmd` |
| test_cli.test_model_gate_allows_complete_model | cli_e2e `model_gate_allows_complete_model` |
| test_cli.test_model_gate_refuses_incomplete_model | cli_e2e `model_gate_refuses_incomplete_model` |
| test_cli.test_run_with_fake_engine_produces_envelope | cli_e2e `run_with_fake_engine_produces_envelope` |
| test_cli.test_run_without_owner_approval_refused | cli_e2e `run_without_owner_approval_refused` |
| test_cli.test_strata_engine_unavailable_path | cli_e2e `strata_engine_unavailable_path` |
| test_cli.test_validate_config_failure_exit_code | cli_e2e `validate_config_failure_exit_code` |
| test_cli.test_validate_repo_configs | config::tests `repo_configs_valid` |
| test_config.test_bad_engine | config::tests `bad_engine` |
| test_config.test_bad_profile_name | config::tests `bad_profile_name` |
| test_config.test_bad_repetitions | config::tests `bad_repetitions` |
| test_config.test_empty_profiles | config::tests `empty_profiles` |
| test_config.test_load_invalid_json | config::tests `load_invalid_json` |
| test_config.test_load_missing_file | config::tests `load_missing_file` |
| test_config.test_matrix_gates_and_workloads | config::tests `matrix_gates_and_workloads` |
| test_config.test_missing_name | config::tests `missing_name` |
| test_config.test_model_placeholder_resolution | config::tests `model_placeholder_resolution` |
| test_config.test_relative_manifest_resolves_against_config_dir | config::tests `relative_manifest_resolves_against_config_dir` |
| test_config.test_repo_configs_valid | config::tests `repo_configs_valid` (also maps test_cli.test_validate_repo_configs) |
| test_config.test_valid | config::tests `valid_config` |
| test_discovery.test_includes_install_status_and_models | discovery::tests `discover_all_shape` |
| test_discovery.test_find_hf_snapshot_fixture | discovery::tests `find_hf_snapshot_fixture` |
| test_discovery.test_non_snapshot_dirs_ignored | discovery::tests `non_snapshot_dirs_ignored` |
| test_discovery.test_complete_fixture_is_capable | discovery::tests `strata_complete_fixture_is_capable` |
| test_discovery.test_engine_present_but_incomplete | discovery::tests `strata_engine_present_but_incomplete` |
| test_discovery.test_missing_install | discovery::tests `strata_missing_install` |
| test_inventory.test_collect_top_level | inventory::tests `collect_top_level` |
| test_inventory.test_collect_windows_structure | inventory::tests `collect_windows_structure` (cfg(windows)) |
| test_inventory.test_digest_deterministic | inventory::tests `digest_deterministic` |
| test_models.test_bad_shard_size | models::tests `bad_shard_size_rejected` |
| test_models.test_missing_keys | models::tests `missing_keys_rejected` |
| test_models.test_checksum_mismatch | models::tests `checksum_mismatch` |
| test_models.test_checksum_pass_and_level | models::tests `checksum_pass_and_level` |
| test_models.test_plain_int_spec_still_supported | models::tests `plain_int_spec_supported` |
| test_models.test_source_recorded | models::tests `source_recorded` |
| test_models.test_all_complete | models::tests `all_complete` |
| test_models.test_corrupt_header | models::tests `corrupt_header` |
| test_models.test_download_activity_detected | models::tests `download_activity_detected` |
| test_models.test_inconsistent_split_totals | models::tests `inconsistent_split_totals` |
| test_models.test_missing_directory | models::tests `missing_directory` |
| test_models.test_missing_shard | models::tests `missing_shard` |
| test_models.test_size_mismatch | models::tests `size_mismatch` |
| test_parsers.test_banner_lines_tolerated | parsers::tests `banner_lines_tolerated` |
| test_parsers.test_empty_array_raises | parsers::tests `empty_array_raises` |
| test_parsers.test_missing_avg_ts_raises | parsers::tests `missing_avg_ts_raises` |
| test_parsers.test_no_json_raises | parsers::tests `no_json_raises` |
| test_parsers.test_parses_fixture | parsers::tests `parses_fixture` |
| test_parsers.test_summary_separates_pp_tg | parsers::tests `summary_separates_pp_tg` |
| test_parsers.test_draft_stats_extracted | parsers::tests `draft_stats_extracted` |
| test_parsers.test_empty_payload | parsers::tests `empty_payload` |
| test_parsers.test_timing_log_line_nomatch | parsers::tests `timing_log_line_nomatch` |
| test_parsers.test_timing_log_lines | parsers::tests `timing_log_lines` |
| test_parsers.test_timings_extracted | parsers::tests `timings_extracted` |
| test_preflight.test_disk_free_current_dir | preflight::tests `disk_free_current_dir` |
| test_preflight.test_download_activity_detected | preflight::tests `download_activity_detected` |
| test_preflight.test_mac_memory_always_unknown | preflight::tests `mac_memory_always_unknown` |
| test_preflight.test_missing_dir_skipped | preflight::tests `missing_dir_skipped` |
| test_preflight.test_missing_model_blocks | preflight::tests `missing_model_blocks` |
| test_preflight.test_no_download_activity | preflight::tests `no_download_activity` |
| test_preflight.test_omlx_probe_reachable_warns | preflight::tests `omlx_probe_reachable_warns` |
| test_preflight.test_omlx_probe_unreachable_is_unknown | preflight::tests `omlx_probe_unreachable_is_unknown` |
| test_preflight.test_preflight_includes_mac_memory_with_probe | preflight::tests `preflight_includes_mac_memory_with_probe` |
| test_preflight.test_run_preflight_no_probe | preflight::tests `run_preflight_no_probe` |
| test_report.test_compare_config_drift_warning | report::tests `compare_config_drift_warning` |
| test_report.test_compare_deltas | report::tests `compare_deltas` |
| test_report.test_compare_non_ok_status_warning | report::tests `compare_non_ok_status_warning` |
| test_report.test_compare_unavailable_metric_reported | report::tests `compare_unavailable_metric_reported` |
| test_report.test_save_load_roundtrip | report::tests `save_load_roundtrip` |
| test_report.test_schema_fields | report::tests `schema_fields` |
| test_runner.test_failure_returncode | runner::tests `failure_returncode` |
| test_runner.test_recorded_env_allowlist | runner::tests `recorded_env_allowlist` |
| test_runner.test_spawn_error | runner::tests `spawn_error` |
| test_runner.test_successful_run_records_everything | runner::tests `successful_run_records_everything` |
| test_runner.test_timeout_kills_and_flags | runner::tests `timeout_kills_and_flags` |

## Rust-only additions (12 tests beyond the Python 77)

| Rust test | Why |
|---|---|
| cancel::tests::token_flags | cancellation primitive |
| cancel::tests::global_singleton | handler/token lifecycle |
| cancel::tests::handler_installs_once (windows) | ctrlc handler install semantics |
| runner::tests::cancellation_terminates_records_and_preserves_logs | M1A-R acceptance: cancel parity (envelope + preserved logs) |
| runner::tests::cancellation_kills_descendant_tree (windows) | M1A-R acceptance: tree-kill verified via CIM query on a harmless TEST-NET ping |
| sha256::tests::nist_vectors | sha2 library regression (NIST vectors) |
| sha256::tests::file_matches_bytes | streaming file checksum path |
| metrics::tests::schema_counts | availability schema regression (3 available / 8 unavailable) |
| metrics::tests::names_sorted_in_output | output stability for parity |
| inventory::tests::civil_dates | dependency-free UTC timestamp correctness |
| engines::tests::parse_error_captured_not_raised | parse failures recorded, never raised |
| engines::tests::unknown_engine_rejected | strata unavailable path at unit level |

## Known behavioral differences (documented, not parity bugs)

1. **Ctrl+C cancellation**: now implemented in Rust (M1A-R acceptance
   correction): `ctrlc` handler → global CancelToken → runner poll → tree kill
   (Windows `taskkill /T /F`; Unix process-group SIGTERM/SIGKILL) → `cancelled`
   envelope with preserved stdout/stderr. The Python path caught
   KeyboardInterrupt instead; behavior is equivalent at the envelope level.
2. **Discovery fixture tests**: Python patched module constants; Rust uses a
   parameterized `strata_install_status_with(...)` core. Same scenarios,
   different mechanism (LazyLock statics are not patchable).
3. **stdout emission**: both emit the envelope to stdout when `--out` is given
   (parity preserved deliberately).
4. **SHA-256**: Rust now delegates to the `sha2` crate (widely reviewed); the
   Python reference uses hashlib. Digest outputs are identical (NIST vectors
   asserted on both sides via the parity harness's verify-models fixture path).