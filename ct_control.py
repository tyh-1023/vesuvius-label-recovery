"""Fixed-location control. Compare equal z ranges with NO lateral search."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ct_check import ncc
from ct_chunks import chunk, fetch, read
from legacy import ROOT, load


def tiles(row, key, radius=15):
    """List every tile needed for a full fixed-location crop, including adjacent ones."""
    center = np.rint(row[key]).astype(int)
    shape = load(ROOT / "cache" / f"{row['index']:02d}" / "target.json")["shape"][1:]
    low = center - radius
    high = center + radius + 1
    if np.any(low < 0) or np.any(high > shape):
        raise ValueError("Control patch exceeds actual target canvas")
    for y in range(low[0] // 128, (high[0] - 1) // 128 + 1):
        for x in range(low[1] // 128, (high[1] - 1) // 128 + 1):
            origin = np.array([y, x]) * 128
            lo = np.maximum(low, origin)
            hi = np.minimum(high, origin + 128)

            def rect(u, v):
                return (slice(None), slice(u[0], v[0]), slice(u[1], v[1]))

            yield dict(row, prediction=origin.tolist()), rect(lo - origin, hi - origin), rect(
                lo - low, hi - low
            )


def control_crop(row, key, radius=15):
    target = None
    for part, src, dst in tiles(row, key, radius):
        tile, _ = read(part, "target")
        if target is None:
            target = np.empty((len(tile), 2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        target[dst] = tile[src]
    return target


def all_tiles(anchors):
    needed = {}
    for row in anchors:
        for key in ("source", "resize", "prediction"):
            for part, _, _ in tiles(row, key):
                path = chunk(part, "target")[0]
                if not path.is_file():
                    needed[path] = part
    return needed


def evaluate(row):
    source, (y, x) = read(row, "source")
    reference = source[:, y - 15 : y + 16, x - 15 : x + 16]
    result = dict(index=row["index"], source_y=row["source"][0], source_x=row["source"][1])
    for key, col in [("source", "identity"), ("resize", "resize"), ("prediction", "geometry")]:
        target = control_crop(row, key)
        best = ncc(target, reference).max()
        result[col] = round(float(best), 6)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    anchors = [r for entry in load(ROOT / "anchors.json") for r in entry["anchors"]]
    missing = all_tiles(anchors)
    if missing:
        if not args.fetch:
            raise SystemExit(f"Missing {len(missing)} controls. Run with --fetch for public data.")
        with ThreadPoolExecutor(2) as pool:
            print(
                "Additional control bytes",
                sum(pool.map(lambda r: fetch(r, "target"), missing.values())),
            )
    results = [evaluate(r) for r in anchors]
    with (ROOT / "ct_control.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for col in ("identity", "resize", "geometry"):
        values = [r[col] for r in results]
        print(col, "minimum, median, maximum", np.round(np.percentile(values, [0, 50, 100]), 5))
    print(
        "Geometry wins against resize",
        sum(r["geometry"] > r["resize"] for r in results),
        "of",
        len(results),
    )
