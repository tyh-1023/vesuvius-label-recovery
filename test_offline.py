"""End-to-end coverage that needs no registry, scan data or internet connection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import offline_demo
from discovery import check
from labels import active_blocks, points
from legacy import load
from patches import CropReader


class OfflinePipelineTests(unittest.TestCase):
    def test_export_without_archive_or_network(self):
        with tempfile.TemporaryDirectory() as work:
            dest = Path(work) / "result"
            with patch("requests.sessions.Session.request", side_effect=AssertionError("network")):
                summary = offline_demo.run(dest)
            self.assertEqual(summary, load(dest / "patch" / "patch.json"))
            self.assertTrue(summary["synthetic"])
            self.assertNotIn("data_license", summary)
            self.assertEqual(summary["nonzero"]["geometry_ok"], 64 * 96)
            self.assertTrue(0 < summary["nonzero"]["inklabels"] < 64 * 96)
            with self.assertRaises(FileExistsError):
                offline_demo.run(dest)

    def test_bounds_and_depth_rejection(self):
        with tempfile.TemporaryDirectory() as work:
            files = offline_demo.fixture(Path(work))
            self.assertFalse((files.root / "old").exists())
            self.assertFalse((files.root / "source.json").exists())
            reader = CropReader(files)
            # A two-voxel normal displacement is 4.8 micrometers.
            rejected = reader.read(offline_demo.ORIGIN, (4, 7), depth_limit_um=4.0)
            self.assertTrue(all(not arr.any() for arr in rejected.values()))
            edge = reader.read((0, 0), (4, 7))
            self.assertTrue(all(not arr.any() for arr in edge.values()))
            with self.assertRaises(ValueError):
                reader.read((238, 319), (4, 7))
            with self.assertRaises(ValueError):
                reader.read((0, 0), (2, 4), roundtrip=0)

    def test_sparse_ink_sampling_and_index_checksum(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            offline_demo.fixture(root)
            selected = points(root, blocks=32, per_block=5)
            self.assertGreater(len(selected), 5)
            source = offline_demo.masks()["inklabels"]
            self.assertTrue(np.all(source[tuple(selected.T)] == 255))
            file = root / "inklabels.shard"
            data = bytearray(file.read_bytes())
            data[-1] ^= 1
            file.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum"):
                active_blocks(root)

    def test_unrecognized_catalog_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Selected records changed"):
            check([{"id": "synthetic"}])


if __name__ == "__main__":
    unittest.main()
