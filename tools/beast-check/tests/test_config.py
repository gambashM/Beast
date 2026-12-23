import json
import tempfile
import unittest
from pathlib import Path

from beast_check.config import ConfigError, load_config, validate

VALID = {
    "name": "test-cfg",
    "engine": "llama-bench",
    "model_args": ["-m", "{model}", "-p", "512"],
    "profiles": {
        "cold": {"repetitions": 5, "settle_s": 10, "pre_actions": []},
        "warm": {"repetitions": 3},
    },
    "timeout_s": 60,
    "env": {"FOO": "bar"},
}


class TestConfigValidation(unittest.TestCase):
    def test_valid(self):
        cfg = validate(dict(VALID))
        self.assertEqual(cfg.name, "test-cfg")
        self.assertEqual(sorted(cfg.profiles), ["cold", "warm"])
        self.assertAlmostEqual(cfg.timeout_s, 60.0)

    def test_model_placeholder_resolution(self):
        cfg = validate(dict(VALID))
        argv = cfg.resolve_model("/x/model.gguf")
        self.assertIn("/x/model.gguf", argv)
        self.assertNotIn("{model}", argv)

    def test_missing_name(self):
        data = dict(VALID); del data["name"]
        with self.assertRaises(ConfigError):
            validate(data)

    def test_bad_engine(self):
        data = dict(VALID); data["engine"] = "vllm"
        with self.assertRaises(ConfigError):
            validate(data)

    def test_empty_profiles(self):
        data = dict(VALID); data["profiles"] = {}
        with self.assertRaises(ConfigError):
            validate(data)

    def test_bad_repetitions(self):
        data = json.loads(json.dumps(VALID))
        data["profiles"]["cold"]["repetitions"] = 0
        with self.assertRaises(ConfigError):
            validate(data)

    def test_bad_profile_name(self):
        data = json.loads(json.dumps(VALID))
        data["profiles"]["Cold Run!"] = {}
        with self.assertRaises(ConfigError):
            validate(data)

    def test_load_missing_file(self):
        with self.assertRaises(ConfigError):
            load_config("does/not/exist.json")

    def test_load_invalid_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            p.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(p)

    def test_repo_configs_valid(self):
        cfgdir = Path(__file__).resolve().parent.parent / "configs" / "matrix"
        found = sorted(cfgdir.glob("*.json"))
        self.assertEqual(len(found), 9,
                         "benchmark matrix must contain exactly 9 configs")
        for p in found:
            with self.subTest(config=p.name):
                cfg = load_config(p)
                self.assertTrue(cfg.profiles)

    def test_matrix_gates_and_workloads(self):
        import json
        cfgdir = Path(__file__).resolve().parent.parent / "configs" / "matrix"
        workload_ids = set()
        for p in sorted(cfgdir.glob("*.json")):
            with self.subTest(config=p.name):
                data = json.loads(p.read_text(encoding="utf-8"))
                self.assertIn("gate", data, "every matrix config declares a gate")
                self.assertIn("status", data)
                self.assertIn(data["status"], ("ready", "gated"))
                wl = data.get("workload")
                self.assertIsNotNone(wl, "every matrix config declares a workload")
                workload_ids.add(wl["id"])
                pf = wl.get("prompt_file")
                if pf:
                    self.assertTrue((p.parent / pf).is_file(),
                                    f"prompt file missing for {p.name}")
        # all three tiers must appear across the matrix
        self.assertEqual(workload_ids, {"short", "medium", "long"})

    def test_relative_manifest_resolves_against_config_dir(self):
        # matrix configs use ../../manifests/... — validation must resolve
        # against the config file's directory, not the CWD.
        import os
        cfgdir = Path(__file__).resolve().parent.parent / "configs" / "matrix"
        old = os.getcwd()
        try:
            os.chdir(Path(cfgdir).parent.parent.parent)  # repo root
            for p in sorted(cfgdir.glob("*.json")):
                with self.subTest(config=p.name):
                    cfg = load_config(p)   # must not raise on manifest paths
                    if cfg.model_manifest:
                        self.assertTrue(cfg.manifest_path().is_file())
        finally:
            os.chdir(old)


if __name__ == "__main__":
    unittest.main()