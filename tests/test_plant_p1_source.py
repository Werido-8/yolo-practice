import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from demo.infer import plant_p1_source


class PlantP1SourceTest(unittest.TestCase):
    def check(self, content, manifest_hash):
        with TemporaryDirectory() as root:
            source = Path(root) / "synthetic.pdf"
            source.write_bytes(content)
            row = {"drawing_id": "external_test", "source": str(source), "sha256": manifest_hash}
            with patch("demo.infer.rows", return_value=[row]):
                return plant_p1_source()

    def test_source_must_match_the_local_manifest_hash(self):
        content = b"synthetic plant page"
        digest = hashlib.sha256(content).hexdigest()
        source, found = self.check(content, digest)
        self.assertEqual((source.name, found), ("synthetic.pdf", digest))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.check(content, "0" * 64)

    def test_missing_or_malformed_manifest_hash_is_rejected(self):
        for value in ("", "not-a-hash", "A" * 64):
            with self.assertRaisesRegex(ValueError, "no reviewed"):
                self.check(b"synthetic plant page", value)


if __name__ == "__main__":
    unittest.main()
