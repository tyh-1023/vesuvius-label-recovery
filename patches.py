"""Fetch a target-grid label crop on demand. Preserve all published categorical planes."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from labels import plane
from migration import PairMap


class CropReader:
    """One reader per pair, reusable across training or review windows."""

    def __init__(self, index):
        self.mapper = PairMap(index)
        self.item = self.mapper.files.record
        self.layers = {k: plane(self.mapper.root, k) for k in self.item["channels"]}
        if not all(np.array_equal(a.shape, self.mapper.old_pixels) for a in self.layers.values()):
            raise ValueError("Channel dimensions differ")

    def read(self, origin, size, depth_limit_um=30.0, roundtrip=1.5):
        """Read a rectangular t2 window by conservative inverse projection.

        Origins and extents are pixel row, column. Rejected pixels are zeroed
        in every layer. geometry_ok is only a geometric consistency indicator.
        """
        start = np.asarray(origin)
        length = np.asarray(size)
        if (
            start.shape != (2,)
            or length.shape != (2,)
            or not np.issubdtype(start.dtype, np.integer)
            or not np.issubdtype(length.dtype, np.integer)
            or np.any(start < 0)
            or np.any(length <= 0)
            or np.any(length > 2048)
            or np.any(start > self.mapper.new_pixels - length)
        ):
            raise ValueError("Choose a positive in-bounds crop up to 2048 × 2048 pixels")
        if not (0 < depth_limit_um <= 1000 and 0 < roundtrip <= 10):
            raise ValueError("Check rejection thresholds")
        n = int(np.prod(length))
        yx = np.zeros((n, 2), dtype=np.int32)
        mask = np.zeros(n, dtype=bool)
        for offset in range(0, n, 16384):
            stop = min(n, offset + 16384)
            points = np.stack(np.divmod(np.arange(offset, stop), length[1]), axis=-1) + start
            src, accepted, _, _ = self.mapper.checked(
                points, inverse=True, roundtrip=roundtrip, depth_limit_um=depth_limit_um
            )
            yx[offset:stop] = np.rint(src).astype(np.int32)
            mask[offset:stop] = accepted
        outputs = {"geometry_ok": mask.reshape(tuple(length)).astype(np.uint8) * 255}
        if mask.any():
            keep = yx[mask]
            first = keep.min(axis=0)
            last = keep.max(axis=0) + 1
            if (
                np.any(first < 0)
                or np.any(last > self.mapper.old_pixels)
                or np.any(last - first > 4096)
            ):
                raise ValueError("Invalid or unexpectedly wide projected source region")
            box = tuple(slice(int(i), int(j)) for i, j in zip(first, last))
            iy, ix = (keep - first).T
        for name, layer in self.layers.items():
            a = np.zeros(n, dtype=np.uint8)
            if mask.any():
                a[mask] = layer[box][iy, ix]
            outputs[name] = a.reshape(tuple(length))
        return outputs

    def write(self, origin, size, destination, **limits):
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        layers = self.read(origin, size, **limits)
        destination.mkdir(parents=True, exist_ok=False)
        for k, v in layers.items():
            tifffile.imwrite(
                destination / (k + ".tif"), v, photometric="minisblack", metadata=None
            )
        data = dict(
            sample=self.item["sample"],
            segment=self.item["id"],
            level=0,
            origin_yx=[int(i) for i in origin],
            shape_yx=[int(i) for i in size],
            depth_limit_um=limits.get("depth_limit_um", 30.0),
            roundtrip_px=limits.get("roundtrip", 1.5),
            interpolation="nearest neighbour, ties to even",
            available=list(layers),
            nonzero={k: int(np.count_nonzero(v)) for k, v in layers.items()},
        )
        if self.mapper.files.synthetic:
            data.update(synthetic=True, provenance="Generated planar example from offline_demo.py")
        else:
            data.update(
                render="s3://vesuvius-challenge-open-data/" + self.item["target_render"],
                label_source="s3://vesuvius-challenge-open-data/" + self.item["labels"],
                limitations="Estimated migration. No source mapping_validity applied. Preserve supervision and validation separately.",
                citation="Vesuvius Challenge - CT Scans of Herculaneum Papyri. See https://scrollprize.org/data#how-to-cite",
                data_license="https://creativecommons.org/licenses/by-nc/4.0/",
            )
        (destination / "patch.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Write a t2 label window from historical 20260918 annotations"
    )
    p.add_argument("index", type=int)
    p.add_argument("y", type=int)
    p.add_argument("x", type=int)
    p.add_argument("destination", type=Path)
    p.add_argument("--size", nargs=2, type=int, default=[256, 256], metavar=("H", "W"))
    p.add_argument("--depth-limit-um", type=float, default=30.0)
    p.add_argument("--roundtrip", type=float, default=1.5)
    args = p.parse_args()
    summary = CropReader(args.index).write(
        [args.y, args.x],
        args.size,
        args.destination,
        depth_limit_um=args.depth_limit_um,
        roundtrip=args.roundtrip,
    )
    print(summary["sample"], summary["segment"], summary["nonzero"])
