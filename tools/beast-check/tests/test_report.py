import json
import tempfile
import unittest
from pathlib import Path

from beast_check import report


def fake_envelope(name="a", pp=100.0, tg=20.0, sha="abc", status="ok"):
    return report.new_envelope(
        "run", name, "llama-bench",
        config_sha256=sha, status=status,
        metrics={"pp_tps": pp, "tg_tps": tg},
    )


class TestEnvelope(unittest.TestCase):
    def test_schema_fields(self):
        env = fake_envelope()
        self.assertEqual(env["schema"], 1)
        self.assertEqual(env["kind"], "run")
        self.assertIn("prefill_throughput_tps", env["metric_availability"])
        self.assertIn("created_utc", env)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "env.json"
            report.save(p, fake_envelope())
            loaded = report.load(p)
            self.assertEqual(loaded["name"], "a")

    def test_compare_deltas(self):
        a = fake_envelope("base", pp=100.0, tg=20.0, sha="x")
        b = fake_envelope("tuned", pp=150.0, tg=25.0, sha="x")
        out = report.compare(a, b)
        self.assertEqual(out["kind"], "compare")
        self.assertFalse(out["config_drift"])
        self.assertAlmostEqual(out["deltas"]["pp_tps"]["pct"], 50.0)
        self.assertAlmostEqual(out["deltas"]["tg_tps"]["abs"], 5.0)

    def test_compare_config_drift_warning(self):
        a = fake_envelope("a", sha="x")
        b = fake_envelope("b", sha="y")
        out = report.compare(a, b)
        self.assertTrue(out["config_drift"])
        self.assertTrue(any("apples-to-apples" in w for w in out["warnings"]))

    def test_compare_unavailable_metric_reported(self):
        a = fake_envelope()
        b = fake_envelope()
        b["metrics"] = {"pp_tps": 100.0}  # tg missing
        out = report.compare(a, b)
        self.assertIsNone(out["deltas"]["tg_tps"]["abs"])
        self.assertIn("unavailable", out["deltas"]["tg_tps"]["note"])

    def test_compare_non_ok_status_warning(self):
        a = fake_envelope(status="ok")
        b = fake_envelope(status="timeout")
        out = report.compare(a, b)
        self.assertTrue(any("timeout" in w for w in out["warnings"]))


if __name__ == "__main__":
    unittest.main()