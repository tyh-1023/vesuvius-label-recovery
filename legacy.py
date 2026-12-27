"""Recover historical TIFXYZ geometry on the dataset's original render grid.

Use only paired, unflipped, full-frame re-registrations. Coordinates are XYZ,
array indices are row,column. This module never reads an archived mesh to
construct a replacement.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from discovery import manifest

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def valid(points):
    return (points[..., 0] != -1) & np.isfinite(points).all(axis=-1)


def read_surface(path):
    return np.stack([tifffile.imread(path / (a + ".tif")) for a in "xyz"], axis=-1)


def resize_axis(b, size, total):
    position = np.clip(
        (np.asarray(b, dtype=np.float32) + np.float32(0.5)) * np.float32(size / total)
        - np.float32(0.5),
        0,
        size - 1,
    )
    left = np.floor(position).astype(np.intp)
    return left, np.minimum(left + 1, size - 1), (position - left.astype(np.float32))[..., None]


class LegacySurface:
    """A virtual old TIFXYZ grid. Sample only rows or vertices needed."""

    def __init__(self, xyz, matrix, canvas, scale):
        a = np.asarray(matrix, dtype=np.float64)
        if a.shape != (3, 4) or not np.isfinite(a).all():
            raise ValueError("Expected finite 3×4 historical affine")
        pixels = np.asarray(canvas)
        counts = pixels * np.asarray(scale)[::-1]
        self.shape = tuple(np.rint(counts).astype(int))
        if (
            len(self.shape) != 2
            or min(self.shape) < 2
            or np.max(np.abs(np.rint(counts) - counts)) > 0.01
        ):
            raise ValueError("Expected a full historical canvas with integral grid dimensions")
        self.source = (xyz @ a[:, :3].T + a[:, 3]).astype("f4")
        self.source[~valid(xyz)] = np.nan

    def sample(self, rows, cols):
        y0, y1, dy = resize_axis(rows, self.source.shape[0], self.shape[0])
        x0, x1, dx = resize_axis(cols, self.source.shape[1], self.shape[1])
        a = self.source[y0, x0] * (1 - dx) + self.source[y0, x1] * dx
        b = self.source[y1, x0] * (1 - dx) + self.source[y1, x1] * dx
        # NaN propagation rejects an invalid corner even at integer knots.
        result = a * (1 - dy) + b * dy
        result[~np.isfinite(result).all(axis=-1)] = -1
        return result

    def strip(self, start, stop):
        return self.sample(np.arange(start, stop)[:, None], np.arange(self.shape[1])[None, :])


@dataclass(frozen=True)
class PairFiles:
    """One local input directory. Downloading always requires the pinned registry."""

    root: Path
    record: dict
    synthetic: bool = False


def resolve_pair(index):
    if isinstance(index, PairFiles):
        return index
    records = manifest()
    if not 0 <= index < len(records):
        raise ValueError("Unknown registry row")
    return PairFiles(ROOT / "cache" / f"{index:02d}", records[index])


def pair(index):
    files = resolve_pair(index)
    listing = files.record
    path = files.root
    shape = load(path / "ink.json")["shape"]
    normalized = read_surface(path / "normalized")
    scale = load(path / "normalized" / "meta.json")["scale"]
    old = LegacySurface(normalized, listing["transform"], shape, scale)
    return old, path


def export_grid(surface, destination, scale, rows=64):
    """Write a fresh TIFXYZ directory by strips. Refuse to replace previous output."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    lo = np.full(3, np.inf)
    hi = -lo
    writers = [
        tifffile.memmap(
            destination / (a + ".tif"),
            shape=surface.shape,
            dtype="f4",
            photometric="minisblack",
            metadata=None,
        )
        for a in "xyz"
    ]
    for top in range(0, surface.shape[0], rows):
        stop = min(top + rows, surface.shape[0])
        out = surface.strip(top, stop)
        for j, w in enumerate(writers):
            w[top:stop] = out[..., j]
        data = out[valid(out)]
        if data.size:
            lo = np.minimum(lo, data.min(axis=0))
            hi = np.maximum(hi, data.max(axis=0))
    for w in writers:
        w.flush()
    if not np.isfinite(lo).all():
        raise ValueError("No valid geometry")
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=destination.stem,
        scale=np.asarray(scale, dtype="f4").tolist(),
        bbox=[lo.tolist(), hi.tolist()],
    )
    (destination / "meta.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Export historical TIFXYZ using normalized source and label dimensions"
    )
    p.add_argument("index", type=int)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    old, root = pair(args.index)
    export_grid(old, args.destination, load(root / "normalized" / "meta.json")["scale"])
    print("Saved", old.shape, args.destination)
