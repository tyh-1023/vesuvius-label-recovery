"""Read a small number of historical and current public raw CT render windows."""

import numpy as np

from discovery import manifest
from legacy import ROOT, load


def chunk(row, side):
    i = row["index"]
    root = ROOT / "cache" / f"{i:02d}"
    if side not in ("source", "target"):
        raise ValueError("Bad side")
    key = "source" if side == "source" else "prediction"
    center = np.rint(row[key]).astype(int)
    y, x = center // 128
    info = load(root / (side + ".json"))
    shape = tuple(info["chunks"])
    delim = info["dimension_separator"]
    compressed = info["compressor"] is not None
    if (
        shape != (info["shape"][0], 128, 128)
        or info["dtype"] != "|u1"
        or not 7 <= shape[0] <= 128
        or info["order"] != "C"
        or (compressed and info["compressor"]["id"] != "blosc")
        or info["filters"]
        or delim not in ("/", ".")
    ):
        raise ValueError("Requires single-depth raw or Blosc Zarr v2 tiles")
    name = manifest()[i][side + "_render"] + f"0/0{delim}{y}{delim}{x}"
    # Compare a 7-plane source template with candidate shifts of up to 12 planes.
    radius = 3 if side == "source" else 15
    start = max(0, shape[0] // 2 - radius)
    stop = min(shape[0], shape[0] // 2 + radius + 1)
    f = root / "ct" / f"{side}-{y}-{x}-{start}-{stop}.raw"
    return (
        f,
        name,
        (stop - start, 128, 128),
        center % 128,
        start * 128**2,
        shape[0] if compressed else 0,
    )


def read(row, side):
    path, _, shape, offset, _, _ = chunk(row, side)
    return np.fromfile(path, dtype=np.uint8).reshape(shape), offset


def fetch(row, side):
    from fetch_pairs import get

    path, key, shape, _, begin, layers = chunk(row, side)
    size = int(np.prod(shape))
    if layers:
        from imagecodecs import blosc_decode

        storage = path.with_suffix(".blosc")
        limit = layers * 128**2
        get(storage, key, cap=limit + 1024)
        payload = storage.read_bytes()
        if int.from_bytes(payload[4:8], "little") != limit:
            raise ValueError("Unexpected decompressed size")
        raw = blosc_decode(payload, out=limit)
        if len(raw) != limit:
            raise ValueError("Bad Blosc tile")
        path.write_bytes(raw[begin : begin + size])
        return size
    headers = {"Range": f"bytes={begin}-{begin+size-1}"}
    if get(path, key, headers=headers, cap=size) != size:
        raise ValueError("Unexpected chunk size")
    return size


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    plans = load(ROOT / "anchors.json")
    tasks = [
        (row, side)
        for selection in plans
        for row in selection["anchors"]
        for side in ("source", "target")
    ]
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(fetch, *t) for t in tasks]
        sizes = [task.result() for task in futures]
    print("CT windows", len(tasks), "total bytes", sum(sizes))
