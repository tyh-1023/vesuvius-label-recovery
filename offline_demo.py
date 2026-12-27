"""End-to-end example with a generated plane and binary masks. No downloads."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
import zarr

from legacy import PairFiles, export_grid, read_surface
from patches import CropReader

ORIGIN = (82, 120)
SIZE = (64, 96)
SCALE = (0.1, 0.1)


def metadata(path, **values):
    path.write_text(json.dumps(values) + "\n", encoding="utf-8")


def grid(folder, xyz, scale):
    folder.mkdir()
    metadata(folder / "meta.json", scale=scale, type="seg", format="tifxyz")
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / f"{axis}.tif", xyz[..., i], compression="lzw", metadata=None)


def masks():
    y, x = np.indices((120, 160))
    supervision = (y >= 42) & (x < 105)
    return {
        "inklabels": 255 * (supervision & ((x + 2 * y) % 13 < 4)).astype("u1"),
        "supervision": 255 * supervision.astype("u1"),
        "validation": 255 * (x >= 81).astype("u1"),
    }


def fixture(root):
    """Make actual LZW TIFFs and one indexed Zarr v3 shard per label plane."""
    root.mkdir(exist_ok=True)
    y, x = np.indices((6, 8))
    xyz = np.stack([20 * x + 600, 20 * y + 400, np.full_like(y, 125)], axis=-1).astype("f4")
    affine = np.eye(3, 4)
    affine[:, 3] = [10, -8, 1]
    grid(root / "normalized", xyz, SCALE)
    # The dense grid's half-cell convention moves the interior by -5 in both
    # tangent directions. Add a known (4, -3, 2) displacement in XYZ voxels.
    shift = np.array([-5 + 4, -5 - 3, 2], dtype="f4")
    grid(root / "new", xyz + affine[:, 3].astype("f4") + shift, (0.025, 0.025))
    metadata(root / "target.json", shape=(9, 240, 320))
    fields = masks()
    for channel, labels in fields.items():
        folder = root / (channel + ".zarr")
        zarr.create_array(
            store=str(folder),
            data=labels,
            zarr_format=3,
            chunks=(32, 32),
            shards=(128, 160),
            fill_value=0,
            compressors=[zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")],
        )
        meta = "ink.json" if channel == "inklabels" else channel + ".json"
        (root / meta).write_bytes((folder / "zarr.json").read_bytes())
        (root / (channel + ".shard")).write_bytes((folder / "c" / "0" / "0").read_bytes())

    record = dict(
        sample="synthetic",
        id="translated-plane",
        transform=affine.tolist(),
        channels=list(fields),
        um=2.4,
    )
    return PairFiles(root, record, synthetic=True)


def expected():
    """Analytic inverse mapping, independent of the iterative geometry solver."""
    y, x = np.indices(SIZE)
    source_y = (y + ORIGIN[0]) // 2 - 3
    source_x = (x + ORIGIN[1]) // 2 + 4
    data = {k: arr[source_y, source_x] for k, arr in masks().items()}
    data["geometry_ok"] = np.full(SIZE, 255, dtype="u1")
    return data


def run(destination):
    """Exercise the same reading, reconstruction and export paths as a public pair."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    restored = destination / "restored.tifxyz"
    patch = destination / "patch"
    with TemporaryDirectory(prefix="label-demo-") as tmp:
        reader = CropReader(fixture(Path(tmp)))
        export_grid(reader.mapper.old, restored, SCALE, rows=3)
        summary = reader.write(ORIGIN, SIZE, patch)
    y, x = np.indices((12, 16))
    # Normalized edge vertices clamp to the first and last sample.
    reference = np.stack(
        [
            610 + np.clip(x * 10 - 5, 0, 140),
            392 + np.clip(y * 10 - 5, 0, 100),
            np.full_like(y, 126),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(read_surface(restored), reference, rtol=0, atol=1e-4)
    for name, values in expected().items():
        np.testing.assert_array_equal(tifffile.imread(patch / (name + ".tif")), values)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=Path("offline-demo"))
    result = run(parser.parse_args().destination)
    print("PASS: 12 x 16 reconstructed vertices and four 64 x 96 output arrays.")
    print("Nonzero pixels", result["nonzero"])
