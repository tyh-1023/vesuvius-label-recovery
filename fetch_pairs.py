"""Materialise only the geometry, annotations and headers of selected open-data pairs."""

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from threading import local

import requests

from discovery import HOME, manifest

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LOCAL = local()


def objects(item, include_dense=False):
    prefix = item["source_mesh"].split("/mesh/")[0]
    yield "ink.json", item["labels"] + "inklabels.zarr/0/zarr.json"
    if include_dense:
        yield "source.json", item["source_render"] + "0/.zarray"
    yield "target.json", item["target_render"] + "0/.zarray"
    for c in item["channels"]:
        if c != "inklabels":
            yield c + ".json", item["labels"] + c + ".zarr/0/zarr.json"
        yield c + ".shard", item["labels"] + c + ".zarr/0/c/0/0"
    for tag, key in (
        ("new", item["target_mesh"]),
        ("normalized", prefix + "/mesh/intermediate/tifxyz_normalized/"),
        ("old", item["source_mesh"]),
    ):
        if tag == "old" and not include_dense:
            continue
        yield tag + "/meta.json", key + "meta.json"
        for axis in "xyz":
            yield f"{tag}/{axis}.tif", key + axis + ".tif"


def get(path, key, headers=None, cap=24 * 1024 * 1024):
    if path.exists():
        return path.stat().st_size
    if not re.fullmatch(r"PHerc[\w]+/segments/[A-Za-z0-9_+\-./]+", key) or ".." in key:
        raise ValueError("Object outside the public segment catalog")
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(3):
        try:
            with LOCAL.session.get(
                BASE + key, headers=headers, timeout=(9, 28), stream=True, allow_redirects=False
            ) as r:
                expected = 206 if headers and "Range" in headers else 200
                if r.status_code != expected:
                    raise ValueError(f"Unexpected response {r.status_code} for {key}")
                if expected == 206:
                    prefix = headers["Range"].replace("bytes=", "bytes ") + "/"
                    if not r.headers.get("Content-Range", "").startswith(prefix):
                        raise ValueError("Server returned unexpected byte range")
                if int(r.headers.get("Content-Length", 0)) > cap:
                    raise ValueError(f"Object exceeds limit {key}")
                data = bytearray()
                for block in r.iter_content(128 * 1024):
                    data.extend(block)
                    if len(data) > cap:
                        raise ValueError("Object exceeded size limit")
            path.parent.mkdir(parents=True, exist_ok=True)
            if r.headers.get("Content-Encoding") in (None, "identity") and len(data) != int(
                r.headers.get("Content-Length", len(data))
            ):
                raise ValueError("Truncated response")
            pending = path.with_name(path.name + ".part")
            pending.write_bytes(data)
            pending.replace(path)
            return len(data)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def populate(idx, item, allow_dense, pool):
    root = HOME / "cache" / f"{idx:02}"
    tasks = {
        n: pool.submit(get, root / n, key, cap=(52 if n.startswith("old/") else 24) * 1024**2)
        for n, key in objects(item, allow_dense)
    }
    total = 0
    for n, result in tasks.items():
        total += result.result()
    print(idx, item["sample"], item["id"], total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rows", nargs="+", type=int)
    p.add_argument("--dense", action="store_true")
    args = p.parse_args()
    pairs = manifest()
    if any(i < 0 or i >= len(pairs) for i in args.rows):
        p.error("Select rows 0 through 15")
    with ThreadPoolExecutor(3) as pool:
        for i in args.rows:
            populate(i, pairs[i], args.dense, pool)
