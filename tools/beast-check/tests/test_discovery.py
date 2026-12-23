import json
import tempfile
import unittest
from pathlib import Path

from beast_check import discovery
from fixtures import gguf_file


class TestLocalModelDiscovery(unittest.TestCase):
    def test_find_hf_snapshot_fixture(self):
        with tempfile.TemporaryDirectory() as t:
            hub = Path(t) / "hub"
            snap = (hub / "models--fake--model" / "snapshots"
                    / ("a" * 40))
            gguf_file(snap / "UD-Q4_K_XL" / "model-00001-of-00002.gguf", 64)
            gguf_file(snap / "model-00002-of-00002.gguf", 64)
            orig = discovery.HF_HUB_CACHES
            orig_beast = discovery.BEAST_MODEL_DIRS
            discovery.HF_HUB_CACHES = [hub]
            discovery.BEAST_MODEL_DIRS = []
            try:
                found = discovery.find_hf_snapshot("*.gguf")
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0]["revision"], "a" * 40)
                self.assertEqual(len(found[0]["files"]), 2)
                models = discovery.find_local_models()
                self.assertEqual(len(models), 2)
                self.assertTrue(all(m["revision"] == "a" * 40 for m in models))
            finally:
                discovery.HF_HUB_CACHES = orig
                discovery.BEAST_MODEL_DIRS = orig_beast

    def test_non_snapshot_dirs_ignored(self):
        with tempfile.TemporaryDirectory() as t:
            hub = Path(t) / "hub"
            (hub / "models--fake--model" / "snapshots" / "not-a-rev").mkdir(parents=True)
            orig = discovery.HF_HUB_CACHES
            discovery.HF_HUB_CACHES = [hub]
            try:
                self.assertEqual(discovery.find_hf_snapshot("*.gguf"), [])
            finally:
                discovery.HF_HUB_CACHES = orig


class TestStrataInstallStatus(unittest.TestCase):
    def _patch(self, **kw):
        orig = {k: getattr(discovery, k) for k in kw}
        for k, v in kw.items():
            setattr(discovery, k, v)
        self.addCleanup(lambda: [setattr(discovery, k, orig[k]) for k in kw])

    def test_missing_install(self):
        with tempfile.TemporaryDirectory() as t:
            self._patch(STRATA_APPDATA=Path(t) / "appdata",
                        STRATA_HOME=Path(t) / "home",
                        STRATA_CONTROL_CANDIDATES=[Path(t) / "ctrl"],
                        STRATA_MODELS_DIR=Path(t) / "models")
            status = discovery.strata_install_status()
            self.assertFalse(status["benchmark_capable"])
            self.assertIsNone(status["engine"])
            self.assertTrue(status["notes"])

    def test_engine_present_but_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            eng = (Path(t) / "appdata" / "components" / "engine"
                   / "0.1.55-windows-x86_64-cuda-cuda13")
            eng.mkdir(parents=True)
            (eng / "strata.exe").write_bytes(b"MZ")
            (eng / "BUILD.json").write_text(
                json.dumps({"version": "0.1.55", "commit": "abc"}),
                encoding="utf-8")
            self._patch(STRATA_APPDATA=Path(t) / "appdata",
                        STRATA_CONTROL_CANDIDATES=[Path(t) / "ctrl"],
                        STRATA_MODELS_DIR=Path(t) / "models")
            status = discovery.strata_install_status()
            self.assertIsNotNone(status["engine"])
            self.assertEqual(status["engine_version"], "0.1.55")
            # control plane + models missing in fixture => not capable
            self.assertFalse(status["benchmark_capable"])

    def test_complete_fixture_is_capable(self):
        with tempfile.TemporaryDirectory() as t:
            eng = (Path(t) / "appdata" / "components" / "engine" / "0.1.55")
            eng.mkdir(parents=True)
            (eng / "strata.exe").write_bytes(b"MZ")
            ctrl = Path(t) / "ctrl" / "serve"
            ctrl.mkdir(parents=True)
            (ctrl / "server.py").write_text("# fake", encoding="utf-8")
            models = Path(t) / "models"
            models.mkdir()
            (models / "m.gguf").write_bytes(b"GGUF")
            self._patch(STRATA_APPDATA=Path(t) / "appdata",
                        STRATA_CONTROL_CANDIDATES=[Path(t) / "ctrl"],
                        STRATA_MODELS_DIR=models)
            status = discovery.strata_install_status()
            self.assertTrue(status["benchmark_capable"])


class TestDiscoverAll(unittest.TestCase):
    def test_includes_install_status_and_models(self):
        out = discovery.discover_all()
        self.assertIn("strata_install_status", out)
        self.assertIn("local_models", out)
        self.assertIn("strata", out)


if __name__ == "__main__":
    unittest.main()