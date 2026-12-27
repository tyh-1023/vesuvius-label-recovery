"""Compare all recovered mesh vertices to the contemporary archival reference."""

import argparse
import csv

import numpy as np
import tifffile

from legacy import ROOT, load, pair, valid


def nbytes(folder):
    return sum((folder / file).stat().st_size for file in ("x.tif", "y.tif", "z.tif", "meta.json"))


def verify(index, rows=64):
    grid, root = pair(index)
    axes = [tifffile.memmap(root / "old" / (a + ".tif"), mode="r") for a in "xyz"]
    if not all(a.shape == grid.shape for a in axes):
        raise ValueError("Reference and computed shape differ")
    count = errors = 0
    maximum = energy = 0.0
    for y in range(0, grid.shape[0], rows):
        stop = min(grid.shape[0], y + rows)
        projected = grid.strip(y, stop)
        original = np.stack([a[y:stop] for a in axes], axis=-1)
        ok, ref = valid(projected), valid(original)
        errors += int(np.sum(ok != ref))
        squared = np.sum((projected - original)[ok & ref].astype("f8") ** 2, axis=-1)
        count += len(squared)
        maximum = max(maximum, float(squared.max(initial=0)))
        energy += float(squared.sum())
    item = load(ROOT / "pairs.json")[index]
    if not count:
        raise ValueError("No common vertices")
    return dict(
        index=index,
        sample=item["sample"],
        segment=item["id"],
        vertices=int(np.prod(grid.shape)),
        common_valid=count,
        mask_disagreements=errors,
        rms_voxels=round(float(np.sqrt(energy / count)), 8),
        max_voxels=round(float(np.sqrt(maximum)), 8),
        archived_mesh_bytes=nbytes(root / "old"),
        normalized_mesh_bytes=nbytes(root / "normalized"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args()
    indices = args.indices or range(len(load(ROOT / "pairs.json")))
    with (ROOT / "geometry.csv").open("w", encoding="utf-8", newline="") as f:
        writer = None
        for idx in indices:
            row = verify(idx)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            print(
                idx,
                row["mask_disagreements"],
                row["max_voxels"],
                row["archived_mesh_bytes"],
                flush=True,
            )
