"""Read single-shard Zarr v3 label planes without unpacking a whole canvas."""

import google_crc32c
import numpy as np
import zarr
from zarr.core.buffer.cpu import Buffer
from zarr.storage import MemoryStore

from legacy import load


def plane(root, channel):
    if channel not in ("inklabels", "supervision", "validation"):
        raise ValueError("Unexpected label field")
    meta = "ink.json" if channel == "inklabels" else channel + ".json"
    buffer = {
        "zarr.json": Buffer.from_bytes((root / meta).read_bytes()),
        "c/0/0": Buffer.from_bytes((root / (channel + ".shard")).read_bytes()),
    }
    array = zarr.open_array(MemoryStore(buffer, read_only=True), mode="r")
    if array.ndim != 2 or array.shards is None or np.any(np.asarray(array.shape) > array.shards):
        raise ValueError("Requires one full Zarr v3 shard")
    if array.dtype != np.dtype("uint8") or array.fill_value != 0:
        raise ValueError("Unexpected categorical label encoding")
    return array


def active_blocks(root):
    """Read only the CRC-checked shard index to pick deterministic sample blocks."""
    meta = load(root / "ink.json")
    (codec,) = meta["codecs"]
    cfg = codec["configuration"]
    if (
        codec["name"] != "sharding_indexed"
        or cfg["index_location"] != "end"
        or cfg["index_codecs"]
        != [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}]
    ):
        raise ValueError("Unknown shard layout")
    shape = np.asarray(meta["chunk_grid"]["configuration"]["chunk_shape"]) // cfg["chunk_shape"]
    length = int(np.prod(shape)) * 16
    with (root / "inklabels.shard").open("rb") as f:
        f.seek(-length - 4, 2)
        data = f.read(length)
        if google_crc32c.value(data) != int.from_bytes(f.read(4), "little"):
            raise ValueError("Failed shard index checksum")
    index = np.frombuffer(data, "<u8").reshape(*shape, 2)
    return np.argwhere(index[..., 0] != np.iinfo("uint64").max)


def subset(values, count):
    if count >= len(values):
        return values
    return values[((np.arange(count) + 0.5) * len(values) / count).astype(int)]


def points(root, blocks=24, per_block=96):
    array = plane(root, "inklabels")
    found = []
    for block in subset(active_blocks(root), blocks):
        start = block * array.chunks
        sl = tuple(slice(int(p), int(p + n)) for p, n in zip(start, array.chunks))
        active = np.argwhere(array[sl] != 0)
        if len(active):
            found.append(start + subset(active, per_block))
    if not found:
        raise ValueError("No labelled pixels in sampled blocks")
    return np.concatenate(found)
