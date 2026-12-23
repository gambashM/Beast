"""CLI end-to-end tests. No model loading, no network, no GPU: the 'engine'
is a fake Python script printing a synthetic llama-bench fixture."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from beast_check import cli  # noqa: E402
from fixtures import FAKE_BENCH_STDOUT, make_fake_engine_script  # noqa: E402


def run_cli(argv) -> int:
    return cli.main(argv)


class TestCliCommands(unittest.TestCase):
    def test_metrics_schema(self):
        self.assertEqual(run_cli(["metrics-schema"]), 0)

    def test_discover(self):
        self.assertEqual(run_cli(["discover"]), 0)

    def test_validate_repo_configs(self):
        cfgdir = ROOT / "configs"
        for p in sorted(cfgdir.glob("*.json")):
            with self.subTest(config=p.name):
                self.assertEqual(run_cli(["validate-config", "--config", str(p)]), 0)

    def test_validate_config_failure_exit_code(self):
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / "bad.json"
            bad.write_text('{"name": "x"}', encoding="utf-8")
            self.assertEqual(run_cli(["validate-config", "--config", str(bad)]), 2)

    def test_dry_run_plans_without_executing(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            fake = make_fake_engine_script(td)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "dry", "engine": "llama-bench",
                "binary": sys.executable,
                "model_args": [str(Path(fake)), "-m", "{model}"],
                "profiles": {"cold": {"repetitions": 2}},
                "timeout_s": 30,
            }), encoding="utf-8")
            out = td / "plan.json"
            run_cli(["run", "--config", str(cfg), "--profile", "cold",
                     "--dry-run", "--no-omlx-probe", "--out", str(out)])
            self.assertTrue(out.is_file(), "dry-run must write a plan envelope")
            plan = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(plan["dry_run"])
            self.assertIn("-r", plan["argv"])  # repetitions injected
            self.assertIn("2", plan["argv"])

    def test_run_without_owner_approval_refused(self):
        """M1A review: a warning alone must not permit execution; real runs
        require the explicit --owner-approved flag."""
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            fake = make_fake_engine_script(td)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "gate-test", "engine": "llama-bench",
                "binary": sys.executable,
                "model_args": [str(fake)],
                "profiles": {"cold": {"repetitions": 1}},
                "timeout_s": 60,
            }), encoding="utf-8")
            rc = run_cli(["run", "--config", str(cfg), "--profile", "cold",
                          "--results-dir", str(td / "r"),
                          "--out", str(td / "env.json")])
            self.assertEqual(rc, 2)
            self.assertFalse((td / "env.json").exists() and
                             json.loads((td / "env.json").read_text())
                             .get("run") is not None)

    def test_run_with_fake_engine_produces_envelope(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            fake = make_fake_engine_script(td)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "fake-run", "engine": "llama-bench",
                "binary": sys.executable,
                "model_args": [str(fake)],
                "profiles": {"cold": {"repetitions": 1}},
                "timeout_s": 60,
            }), encoding="utf-8")
            results = td / "results"
            out = td / "env.json"
            rc = run_cli(["run", "--config", str(cfg), "--profile", "cold",
                          "--owner-approved",
                          "--results-dir", str(results), "--out", str(out)])
            self.assertEqual(rc, 0, f"expected rc 0, got {rc}")
            env = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(env["status"], "ok")
            self.assertAlmostEqual(env["metrics"]["pp_tps"], 500.0)
            self.assertAlmostEqual(env["metrics"]["tg_tps"], 25.0)
            self.assertEqual(env["run"]["exit_reason"], "completed")
            self.assertTrue(Path(env["run"]["stdout_path"]).is_file())
            self.assertIn("prefill_throughput_tps", env["metric_availability"])

    def test_compare_cli(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            a = td / "a.json"
            b = td / "b.json"
            a.write_text(json.dumps({"schema": 1, "kind": "run", "name": "a",
                                     "engine": "llama-bench", "status": "ok",
                                     "config_sha256": "x",
                                     "metrics": {"pp_tps": 100.0, "tg_tps": 20.0}}),
                         encoding="utf-8")
            b.write_text(json.dumps({"schema": 1, "kind": "run", "name": "b",
                                     "engine": "llama-bench", "status": "ok",
                                     "config_sha256": "x",
                                     "metrics": {"pp_tps": 120.0, "tg_tps": 22.0}}),
                         encoding="utf-8")
            out = td / "cmp.json"
            rc = run_cli(["compare", str(a), str(b), "--out", str(out)])
            self.assertEqual(rc, 0)
            cmp = json.loads(out.read_text(encoding="utf-8"))
            self.assertAlmostEqual(cmp["deltas"]["pp_tps"]["pct"], 20.0)

    def test_strata_engine_unavailable_path(self):
        """Strata is not benchmark-capable on this machine: run must fail
        cleanly with status 'unavailable', never attempt an install."""
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "strata-x", "engine": "strata",
                "model_args": [],
                "profiles": {"cold": {"repetitions": 1}},
                "timeout_s": 30,
            }), encoding="utf-8")
            out = td / "env.json"
            rc = run_cli(["run", "--config", str(cfg), "--profile", "cold",
                          "--owner-approved",
                          "--results-dir", str(td / "r"), "--out", str(out)])
            self.assertEqual(rc, 1)
            env = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(env["status"], "unavailable")
            self.assertIn("strata", env["error"].lower())

    def test_model_gate_refuses_incomplete_model(self):
        """M1A review: incomplete/missing models cannot launch inference."""
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            model_dir = td / "models"
            model_dir.mkdir()
            # only shard 1 present, shard 2 missing
            from fixtures import gguf_file
            gguf_file(model_dir / "m-00001-of-00002.gguf", 64)
            manifest = td / "manifest.json"
            manifest.write_text(json.dumps({
                "name": "fake", "source": {"local_path": str(model_dir)},
                "shards": {"m-00001-of-00002.gguf": 64,
                           "m-00002-of-00002.gguf": 64}}),
                encoding="utf-8")
            fake = make_fake_engine_script(td)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "gate-model", "engine": "llama-bench",
                "binary": sys.executable,
                "model_manifest": str(manifest),
                "model_args": [str(fake)],
                "profiles": {"cold": {"repetitions": 1}},
                "timeout_s": 60,
            }), encoding="utf-8")
            out = td / "env.json"
            rc = run_cli(["run", "--config", str(cfg), "--profile", "cold",
                          "--owner-approved", "--results-dir", str(td / "r"),
                          "--out", str(out)])
            self.assertEqual(rc, 4)
            env = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(env["status"], "model_incomplete")
            self.assertIn("model_gate", env)
            self.assertFalse(env["model_gate"]["complete"])

    def test_model_gate_allows_complete_model(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            model_dir = td / "models"
            model_dir.mkdir()
            from fixtures import gguf_file
            gguf_file(model_dir / "m-00001-of-00002.gguf", 64)
            gguf_file(model_dir / "m-00002-of-00002.gguf", 64)
            manifest = td / "manifest.json"
            manifest.write_text(json.dumps({
                "name": "fake", "source": {"local_path": str(model_dir)},
                "shards": {"m-00001-of-00002.gguf": 64,
                           "m-00002-of-00002.gguf": 64}}),
                encoding="utf-8")
            fake = make_fake_engine_script(td)
            cfg = td / "cfg.json"
            cfg.write_text(json.dumps({
                "name": "gate-ok", "engine": "llama-bench",
                "binary": sys.executable,
                "model_manifest": str(manifest),
                "model_args": [str(fake)],
                "profiles": {"cold": {"repetitions": 1}},
                "timeout_s": 60,
            }), encoding="utf-8")
            out = td / "env.json"
            rc = run_cli(["run", "--config", str(cfg), "--profile", "cold",
                          "--owner-approved", "--results-dir", str(td / "r"),
                          "--out", str(out)])
            self.assertEqual(rc, 0)
            env = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(env["status"], "ok")
            self.assertTrue(env["model_gate"]["complete"])


if __name__ == "__main__":
    unittest.main()