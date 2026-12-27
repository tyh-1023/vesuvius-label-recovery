"""Offline tests. Public-data cases require the optional cached fixtures."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ct_check import ncc
from legacy import ROOT, LegacySurface, export_grid, load, read_surface, valid
from migration import PairMap


def planar():
    y, x = np.mgrid[:9, :11]
    xyz = np.stack([20 * x + 600, 20 * y + 400, np.full_like(x, 125)], axis=-1).astype("f4")
    mapping = PairMap.__new__(PairMap)
    mapping.old = LegacySurface(xyz, np.eye(3, 4), (180, 220), (0.05, 0.05))
    mapping.new = xyz + np.array([4.0, -3.0, 2.0], dtype=np.float32)
    mapping.old_scale = mapping.new_scale = np.array([0.05, 0.05])
    mapping.old_pixels = mapping.new_pixels = np.array([180, 220])
    mapping.old_shape = mapping.new_shape = np.array([9, 11])
    mapping.um = 2.4
    return mapping


class TransferTests(unittest.TestCase):
    def test_planar_translation(self):
        p = planar()
        a = np.array([[54, 74], [43, 97], [118, 147]])
        q, ok, error, depth = p.checked(a)
        np.testing.assert_allclose(q, a + [3, -4], atol=1.0e-5)
        np.testing.assert_allclose(error, 0, atol=1.0e-5)
        np.testing.assert_allclose(depth, -2, atol=1.0e-5)
        self.assertTrue(ok.all())
        self.assertFalse(p.checked(a, depth_limit_um=4.0)[1].any())
        r, accepted, _, _ = p.checked(q, inverse=True)
        np.testing.assert_allclose(r, a, atol=1.0e-5)
        self.assertTrue(accepted.all())

    def test_singularity_hole_and_outside_are_rejected(self):
        p = planar()
        p.new[3, 4, :] = -1
        points = np.array([[61.0, 81.0], [-50.0, 0.0], [170.0, 300.0]])
        q, ok, _, _ = p.checked(points)
        self.assertFalse(ok.any())
        p.new.fill(42)
        self.assertFalse(p.checked([[63, 82]])[1][0])
        with self.assertRaises(ValueError):
            p.checked([[float("nan"), 10.0]])

    def test_bilinear_legacy_and_export(self):
        xyz = np.array([[[1, 2, 3], [3, 4, 5]], [[5, 6, 7], [7, 8, 9]]], dtype="f4")
        grid = LegacySurface(xyz, np.eye(3, 4), (80, 80), (0.05, 0.05))
        a = grid.strip(0, 4)
        np.testing.assert_allclose(a[1, 1], [2.5, 3.5, 4.5])
        np.testing.assert_array_equal(a[0, 0], xyz[0, 0])
        np.testing.assert_array_equal(a[-1, -1], xyz[-1, -1])
        with tempfile.TemporaryDirectory(dir=ROOT) as local:
            dest = Path(local) / "test.tifxyz"
            export_grid(grid, dest, [0.05, 0.05], rows=1)
            np.testing.assert_array_equal(read_surface(dest), a)
            self.assertEqual(load(dest / "meta.json")["bbox"], [[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]])
            with self.assertRaises(FileExistsError):
                export_grid(grid, dest, [0.05, 0.05])
        xyz[0, 0] = -1
        grid = LegacySurface(xyz, np.eye(3, 4), (80, 80), (0.05, 0.05))
        self.assertFalse(valid(grid.strip(1, 2))[0, 1])
        self.assertTrue(valid(grid.strip(3, 4))[0, 3])
        with self.assertRaises(ValueError):
            LegacySurface(xyz, np.eye(3, 4), (85, 80), (0.05, 0.05))

    def test_ncc_against_slow_windows(self):
        rng = np.random.default_rng(543)
        a = rng.integers(0, 255, size=(7, 11, 9), dtype=np.uint8)
        sample = a[2:5, 2:7, 4:8]
        score = ncc(a, sample)
        self.assertEqual(np.unravel_index(score.argmax(), score.shape), (2, 2, 4))
        for z, y, x in [(0, 1, 1), (2, 2, 4), (4, 6, 5)]:
            expected = np.corrcoef(a[z : z + 3, y : y + 5, x : x + 4].ravel(), sample.ravel())[
                0, 1
            ]
            self.assertAlmostEqual(score[z, y, x], expected, places=8)
        self.assertEqual(ncc(a, np.ones_like(sample)).max(), 0)


@unittest.skipUnless(
    (ROOT / "cache" / "07" / "inklabels.shard").is_file()
    and (ROOT / "cache" / "05" / "inklabels.shard").is_file(),
    "Requires cached public fixtures 5 and 7",
)
class RealDataTests(unittest.TestCase):
    def test_window_categorical_and_rejection(self):
        from patches import CropReader

        item = CropReader(7)
        layers = item.read([9132, 13733], [32, 32])
        self.assertEqual(set(layers), {"inklabels", "supervision", "validation", "geometry_ok"})
        for name, a in layers.items():
            self.assertTrue(np.isin(a, [0, 255]).all(), name)
        self.assertEqual(layers["inklabels"][16, 16], 255)
        self.assertEqual(layers["supervision"][16, 16], 255)
        self.assertEqual(layers["validation"][16, 16], 255)
        self.assertEqual(layers["geometry_ok"][16, 16], 255)
        with self.assertRaises(ValueError):
            item.read([-1, 0], [32, 32])
        with self.assertRaises(ValueError):
            item.read([0, 0], [4096, 4096])
        filtered = item.read([9132, 13733], [32, 32], depth_limit_um=1.0e-9)
        self.assertTrue(all((v == 0).all() for v in filtered.values()))
        other = CropReader(5).read([2452, 807], [32, 32])
        self.assertNotIn("validation", other)

    @unittest.skipUnless(
        (ROOT / "cache" / "05" / "old" / "x.tif").is_file(), "Requires dense reference 5"
    )
    def test_real_geometry(self):
        from verify_geometry import verify

        result = verify(5)
        self.assertEqual(result["mask_disagreements"], 0)
        self.assertLess(result["max_voxels"], 0.002)


if __name__ == "__main__":
    unittest.main()
