import tempfile
import unittest
from pathlib import Path

from beast_check import runner
from fixtures import make_fake_engine_script, make_slow_script, python_cmd


class TestRunner(unittest.TestCase):
    def test_successful_run_records_everything(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            script = make_fake_engine_script(td)
            res = runner.run(python_cmd(script), logdir=td / "logs",
                             label="t", env={"BEAST_TEST": "1"}, timeout_s=30)
            self.assertTrue(res.ok)
            self.assertFalse(res.timed_out)
            self.assertFalse(res.cancelled)
            self.assertEqual(res.exit_reason, "completed")
            self.assertIsNotNone(res.duration_s)
            self.assertGreaterEqual(res.duration_s, 0)
            d = res.to_dict()
            self.assertEqual(d["env"]["BEAST_TEST"], "1")
            self.assertTrue(Path(d["stdout_path"]).is_file())
            self.assertIn("FakeGPU",
                          Path(d["stdout_path"]).read_text(encoding="utf-8"))

    def test_timeout_kills_and_flags(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            script = make_slow_script(td, seconds=30)
            res = runner.run(python_cmd(script), timeout_s=1, logdir=td)
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_reason, "timeout")
            self.assertLess(res.duration_s, 20)

    def test_spawn_error(self):
        res = runner.run([str(Path("definitely") / "no-such-binary.exe")],
                         timeout_s=5)
        self.assertEqual(res.exit_reason, "spawn_error")
        self.assertFalse(res.ok)

    def test_failure_returncode(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            script = td / "fail.py"
            script.write_text("import sys; sys.exit(3)", encoding="utf-8")
            res = runner.run(python_cmd(str(script)), timeout_s=10)
            self.assertEqual(res.returncode, 3)
            self.assertFalse(res.ok)
            self.assertEqual(res.exit_reason, "completed")

    def test_recorded_env_allowlist(self):
        env = runner.recorded_env({"CUSTOM": "x"})
        self.assertEqual(env["CUSTOM"], "x")
        # allowlisted keys only from os.environ; a random one must not leak in
        import os
        os.environ["BEAST_SECRET_SHOULD_NOT_APPEAR"] = "x"
        try:
            env2 = runner.recorded_env()
            self.assertNotIn("BEAST_SECRET_SHOULD_NOT_APPEAR", env2)
        finally:
            del os.environ["BEAST_SECRET_SHOULD_NOT_APPEAR"]


if __name__ == "__main__":
    unittest.main()