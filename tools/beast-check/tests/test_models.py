import json
import tempfile
import unittest
from pathlib import Path

from beast_check import models
from fixtures import gguf_file

MANIFEST = {
    "name": "fake-model",
    "shards": {
        "fake-00001-of-00002.gguf": 64,
        "fake-00002-of-00002.gguf": 128,
    },
}


def write_manifest(td: Path) -> Path:
    p = td / "manifest.json"
    p.write_text(json.dumps(MANIFEST), encoding="utf-8")
    return p


class TestManifestLoading(unittest.TestCase):
    def test_missing_keys(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.json"
            p.write_text('{"name": "x"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                models.load_manifest(p)

    def test_bad_shard_size(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "m.json"
            p.write_text(json.dumps({"name": "x", "shards": {"a.gguf": -1}}),
                         encoding="utf-8")
            with self.assertRaises(ValueError):
                models.load_manifest(p)


class TestVerify(unittest.TestCase):
    def test_all_complete(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            mp = write_manifest(td)
            gguf_file(td / "fake-00001-of-00002.gguf", 64)
            gguf_file(td / "fake-00002-of-00002.gguf", 128)
            res = models.verify(mp, td)
            self.assertTrue(res.complete)
            self.assertFalse(res.download_active)
            self.assertEqual([s.state for s in res.shards], ["complete", "complete"])

    def test_missing_shard(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            mp = write_manifest(td)
            gguf_file(td / "fake-00001-of-00002.gguf", 64)
            res = models.verify(mp, td)
            self.assertFalse(res.complete)
            self.assertEqual(res.shards[1].state, "missing")

    def test_size_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            mp = write_manifest(td)
            gguf_file(td / "fake-00001-of-00002.gguf", 64)
            gguf_file(td / "fake-00002-of-00002.gguf", 100)  # wrong size
            res = models.verify(mp, td)
            self.assertFalse(res.complete)
            self.assertEqual(res.shards[1].state, "size_mismatch")

    def test_corrupt_header(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            mp = write_manifest(td)
            (td / "fake-00001-of-00002.gguf").write_bytes(b"XXXX" + b"\x00" * 60)
            gguf_file(td / "fake-00002-of-00002.gguf", 128)
            res = models.verify(mp, td)
            self.assertFalse(res.complete)
            self.assertEqual(res.shards[0].state, "corrupt_header")

    def test_download_activity_detected(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            mp = write_manifest(td)
            gguf_file(td / "fake-00001-of-00002.gguf", 64)
            (td / "fake-00002-of-00002.gguf.lock").write_bytes(b"")
            res = models.verify(mp, td)
            self.assertFalse(res.complete)
            self.assertTrue(res.download_active)
            self.assertTrue(res.shards[1].downloading)

    def test_missing_directory(self):
        with tempfile.TemporaryDirectory() as t:
            mp = write_manifest(Path(t))
            res = models.verify(mp, Path(t) / "nope")
            self.assertFalse(res.complete)
            self.assertTrue(any("does not exist" in n for n in res.notes))

    def test_inconsistent_split_totals(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            p = td / "m.json"
            p.write_text(json.dumps({"name": "x", "shards": {
                "a-00001-of-00002.gguf": 64,
                "b-00001-of-00003.gguf": 64}}), encoding="utf-8")
            res = models.verify(p, td)
            self.assertTrue(any("inconsistent split totals" in n for n in res.notes))


class TestManifestV2Checksums(unittest.TestCase):
    def _sha256(self, path: Path) -> str:
        import hashlib
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_checksum_pass_and_level(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            p = td / "m.json"
            sha = None
            # write manifest after creating files so we know the hashes
            gguf_file(td / "a-00001-of-00001.gguf", 64)
            sha = self._sha256(td / "a-00001-of-00001.gguf")
            p.write_text(json.dumps({
                "name": "x",
                "source": {"revision": "r" * 40},
                "shards": {"a-00001-of-00001.gguf": {"size": 64, "sha256": sha}}}),
                encoding="utf-8")
            res = models.verify(p, td, checksums=True)
            self.assertTrue(res.complete)
            self.assertEqual(res.verification_level, "size+magic+sha256")
            self.assertTrue(res.shards[0].sha256_ok)

    def test_checksum_mismatch(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            p = td / "m.json"
            gguf_file(td / "a-00001-of-00001.gguf", 64)
            p.write_text(json.dumps({
                "name": "x",
                "shards": {"a-00001-of-00001.gguf":
                           {"size": 64, "sha256": "0" * 64}}}),
                encoding="utf-8")
            res = models.verify(p, td, checksums=True)
            self.assertFalse(res.complete)
            self.assertEqual(res.shards[0].state, "checksum_mismatch")

    def test_plain_int_spec_still_supported(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            p = td / "m.json"
            gguf_file(td / "a-00001-of-00001.gguf", 64)
            p.write_text(json.dumps({"name": "x",
                                     "shards": {"a-00001-of-00001.gguf": 64}}),
                         encoding="utf-8")
            res = models.verify(p, td)
            self.assertTrue(res.complete)
            self.assertEqual(res.verification_level, "size+magic")
            self.assertIsNone(res.shards[0].sha256_ok)

    def test_source_recorded(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            p = td / "m.json"
            gguf_file(td / "a-00001-of-00001.gguf", 64)
            p.write_text(json.dumps({
                "name": "x",
                "source": {"repo": "org/repo", "revision": "r" * 40},
                "shards": {"a-00001-of-00001.gguf": 64}}),
                encoding="utf-8")
            res = models.verify(p, td)
            self.assertEqual(res.source.get("repo"), "org/repo")
            self.assertEqual(res.to_dict()["source"]["revision"], "r" * 40)


if __name__ == "__main__":
    unittest.main()