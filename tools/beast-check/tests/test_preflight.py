import tempfile
import unittest
from pathlib import Path

from beast_check import preflight as pf
from fixtures import gguf_file


class TestPreflight(unittest.TestCase):
    def test_download_activity_detected(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            (td / "shard.lock").write_bytes(b"")
            check = pf.check_download_active(str(td))
            self.assertEqual(check.status, "warn")
            self.assertIn("do not interrupt", check.detail)

    def test_no_download_activity(self):
        with tempfile.TemporaryDirectory() as t:
            check = pf.check_download_active(t)
            self.assertEqual(check.status, "pass")

    def test_missing_dir_skipped(self):
        check = pf.check_download_active("Z:/no/such/dir")
        self.assertEqual(check.status, "skipped")

    def test_disk_free_current_dir(self):
        check = pf.check_disk_free(".", min_gb=0.0001)
        self.assertEqual(check.status, "pass")

    def test_run_preflight_no_probe(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            gguf_file(td / "m.gguf", 16)
            result = pf.run_preflight(model_paths=[str(td / "m.gguf")],
                                      omlx_probe=False)
            names = {c.name for c in result.checks}
            self.assertIn(f"model:{td / 'm.gguf'}", names)
            self.assertNotIn("omlx_reachable", names)

    def test_missing_model_blocks(self):
        result = pf.run_preflight(model_paths=["Z:/no/such/model.gguf"],
                                  omlx_probe=False)
        self.assertFalse(result.ok)

    def test_omlx_probe_unreachable_is_unknown(self):
        """M1A review correction: an unreachable endpoint proves NOTHING —
        it must be classified UNKNOWN, never 'pass'."""
        # 192.0.2.0/24 is TEST-NET-1 (RFC 5737): guaranteed non-routable.
        check = pf.check_omlx("192.0.2.1", 8080, timeout_s=1.0)
        self.assertEqual(check.status, "unknown")
        self.assertIn("UNKNOWN", check.detail)

    def test_omlx_probe_reachable_warns(self):
        import socket
        import threading
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        def _accept():
            conn, _ = srv.accept()
            conn.close()
        try:
            threading.Thread(target=_accept, daemon=True).start()
            check = pf.check_omlx("127.0.0.1", port, timeout_s=2.0)
            self.assertEqual(check.status, "warn")
        finally:
            srv.close()

    def test_mac_memory_always_unknown(self):
        check = pf.check_mac_memory()
        self.assertEqual(check.status, "unknown")

    def test_preflight_includes_mac_memory_with_probe(self):
        result = pf.run_preflight(omlx_probe=False)
        names = {c.name for c in result.checks}
        self.assertNotIn("mac_memory", names)  # only added with probe
        result2 = pf.run_preflight(omlx_probe=True)
        names2 = {c.name for c in result2.checks}
        # probe path adds omlx + mac_memory checks (mac probe target may be
        # unreachable from tests; both are non-blocking by design)
        self.assertIn("mac_memory", names2)


if __name__ == "__main__":
    unittest.main()