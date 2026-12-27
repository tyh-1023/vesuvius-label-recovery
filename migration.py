"""Map between label and t2 render pixels for a single matched registration.

Absent vertices, singular cells and large physical residuals are excluded. No
anatomical landmarks, other meshes, or intensity windows are used during fitting.
"""

import numpy as np

from legacy import load, pair, read_surface, resolve_pair, valid


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def surface(mesh, coords):
    """Return XYZ, its two grid tangents and a strict four-corner validity mask."""
    maximum = np.asarray(mesh.shape[:2]) - 1
    inside = np.all((coords >= 0) & (coords < maximum), axis=-1)
    ij = np.floor(np.clip(coords, 0, maximum - 1)).astype(np.intp)
    y, x = ij.T
    frac = coords - ij
    fy = frac[:, 0:1]
    fx = frac[:, 1:2]
    if hasattr(mesh, "sample"):

        def read(y, x):
            return mesh.sample(y, x)

    else:

        def read(y, x):
            return mesh[y, x]

    a, b, c, d = read(y, x), read(y, x + 1), read(y + 1, x), read(y + 1, x + 1)
    mask = inside & valid(a) & valid(b) & valid(c) & valid(d)
    dy = (c - a) * (1 - fx) + (d - b) * fx
    dx = (b - a) * (1 - fy) + (d - c) * fy
    pos = a + (b - a) * fx + dy * fy
    return pos, dy, dx, mask


class PairMap:
    def __init__(self, index):
        self.files = resolve_pair(index)
        self.um = float(self.files.record["um"])
        self.old, self.root = pair(self.files)
        self.new = read_surface(self.root / "new")
        self.old_pixels = np.asarray(load(self.root / "ink.json")["shape"])
        self.new_pixels = np.asarray(load(self.root / "target.json")["shape"][1:])
        self.old_shape = np.asarray(self.old.shape)
        self.new_shape = np.asarray(self.new.shape[:2])
        self.old_scale = self.old_shape / self.old_pixels
        self.new_scale = np.asarray(load(self.root / "new" / "meta.json")["scale"])[::-1]
        if self.old.source.shape[:2] != self.new.shape[:2]:
            raise ValueError("Different mesh topology")
        if np.max(np.abs(self.new_pixels - self.new_shape / self.new_scale)) > 2:
            raise ValueError("Unexpected target geometry")

    def transform(self, points, inverse=False):
        """YX pixels (zero-based) to YX pixels. Also returns distance and signed depth."""
        src, dst = self.old, self.new
        ss, ds = self.old_scale, self.new_scale
        shape, new_shape = self.old_shape, self.new_shape
        sh, wh = self.old_pixels, self.new_pixels
        if inverse:
            src, dst = dst, src
            ss, ds = ds, ss
            shape, new_shape = new_shape, shape
            sh, wh = wh, sh
        xy = np.asarray(points, dtype=float)
        uv = shape / 2 + (xy + 0.5 - sh / 2) * ss
        origin, _, _, ok = surface(src, uv)
        uv0 = (uv + 0.5) * new_shape / shape - 0.5
        q = uv0.copy()
        best = np.full(len(q), np.inf)
        bestq = q.copy()
        depth = np.zeros_like(best)
        for _ in range(5):
            xyz, dy, dx, inside = surface(dst, q)
            diff = origin - xyz
            a, b, c = dot(dy, dy), dot(dx, dx), dot(dy, dx)
            det = a * b - c * c
            ok &= inside & (det > 1e-6 * a * b)
            e = dot(diff, diff)
            take = ok & (e < best)
            best[take] = e[take]
            bestq[take] = q[take]
            depth[take] = dot(np.cross(dx[take], dy[take]), diff[take]) / np.sqrt(det[take])
            u, v = dot(dy, diff), dot(dx, diff)
            step = (
                np.stack([b * u - c * v, a * v - c * u], axis=-1) / np.where(ok, det, 1)[:, None]
            )
            q += np.where(ok[:, None], np.clip(step, -0.7, 0.7), 0)
        pixels = (bestq - new_shape / 2) / ds + wh / 2 - 0.5
        outside = np.any((pixels < 0) | (pixels > wh - 1), axis=-1)
        best[outside] = np.inf
        return pixels, np.sqrt(best), depth

    def checked(self, points, inverse=False, roundtrip=1.5, depth_limit_um=30.0):
        """Conservatively exclude holes, distant projections and non-invertible jumps."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
            raise ValueError("Expected finite N×2 row/column pixel coordinates")
        mapped, distance, depth = self.transform(points, inverse=inverse)
        back, reverse_distance, _ = self.transform(mapped, inverse=not inverse)
        error = np.linalg.norm(points - back, axis=1)
        ok = (np.maximum(distance, reverse_distance) * self.um <= depth_limit_um) & (
            error <= roundtrip
        )
        return mapped, ok, error, depth
