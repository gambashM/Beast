import sys
import unittest

from beast_check import inventory


class TestInventory(unittest.TestCase):
    def test_digest_deterministic(self):
        inv = {"a": 1, "b": [1, 2]}
        self.assertEqual(inventory.digest(inv), inventory.digest(dict(inv)))
        self.assertNotEqual(inventory.digest(inv), inventory.digest({"a": 2}))

    @unittest.skipUnless(sys.platform == "win32", "Windows-only collection")
    def test_collect_windows_structure(self):
        inv = inventory.collect_windows()
        for key in ("cpu", "ram", "gpu", "disks", "nics", "os"):
            self.assertIn(key, inv, f"missing inventory section: {key}")
        # values are either data or explicit "unavailable: ..." strings —
        # never silently missing
        for key, val in inv.items():
            self.assertIsNotNone(val, f"{key} is None")

    def test_collect_top_level(self):
        inv = inventory.collect()
        for key in ("collected_at", "python", "hostname", "inventory"):
            self.assertIn(key, inv)


if __name__ == "__main__":
    unittest.main()