"""Select matched papyrus labels and current surfaces from a public 2026 manifest."""

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

BUCKET = "s3://vesuvius-challenge-open-data/"
HOME = Path(__file__).resolve().parent
URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json"
PIN = "2568323b4cd9dd2d155a2714d1ed8974baadd55c94911746c0bc33c43bfd89d3"


def check(items):
    snapshot = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(snapshot).hexdigest() != PIN:
        raise ValueError(
            "Selected records changed. Use the original 2026-12 catalog snapshot or its pairs.json."
        )
    return items


def manifest():
    return check(json.loads((HOME / "pairs.json").read_text(encoding="utf-8")))


def download(path):
    import requests

    if path.exists():
        raise FileExistsError("A catalog already exists. Run without --download to re-use it.")
    raw = bytearray()
    with requests.get(URL, timeout=(9, 90), allow_redirects=False, stream=True) as response:
        if response.status_code != 200:
            raise ValueError(f"Unexpected catalog status {response.status_code}")
        for piece in response.iter_content(1024**2):
            raw.extend(piece)
            if len(raw) > 140 * 1024**2:
                raise ValueError("Catalog exceeds expected size")
    if raw[:2] != b"\x1f\x8b":
        raw = gzip.compress(raw, compresslevel=3)
    with path.open("xb") as dest:
        dest.write(raw)


def public_path(row):
    for origin in row["origins"]:
        if any(
            r.get("url", "").rstrip("/") + "/" == BUCKET and r.get("usage") == "public-read"
            for r in origin["access_roots"]
        ):
            return origin["path"]
    return None


def catalog(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)["samples"]


def records(samples):
    for sample, group in sorted(samples.items()):
        for sid, seg in sorted(group["segments"].items()):
            entries = {
                public_path(d): d for d in seg["data"] if d.get("origins") and public_path(d)
            }
            for lp, lab in entries.items():
                if lab["type"] != "ink-labels" or lab["properties"].get("label_set") != "20260918":
                    continue
                tgt = lab["creation_info"]["target"]
                render = tgt["render"].removeprefix(BUCKET)
                supersession = (entries[render]["properties"] or {}).get("superseded_by")
                if not supersession:
                    continue
                mesh = [
                    p
                    for p, d in entries.items()
                    if d["type"] == "tifxyz-transformed"
                    and d["parameters"].get("target_volume") == tgt["volume"]
                    and (d["properties"] or {}).get("superseded_by")
                ]
                if len(mesh) != 1:
                    raise ValueError(f"{sid} requires a unique public source mesh")
                m = mesh[0]
                if "tifxyz" in tgt and tgt["tifxyz"] != BUCKET + m:
                    raise ValueError("Mismatched label target")
                t = entries[m]["properties"]["superseded_by"]["path"]
                tr = supersession["path"]
                if not (
                    entries[t]["parameters"]["target_volume"]
                    == entries[tr]["parameters"]["target_volume"]
                    == tgt["volume"]
                ):
                    raise ValueError("Mismatched target volumes")
                old = entries[m]["creation_info"]["derived_from"]["source_path"]
                new = entries[t]["creation_info"]["derived_from"]["source_path"]
                if old != new:
                    raise ValueError("Only matched re-registrations of one underlying mesh")
                if not all(
                    re.fullmatch(r"[a-zA-Z0-9_.+/-]+", x)
                    and ".." not in x
                    and x.startswith(sample + "/segments/")
                    for x in [lp, m, render, tr, t]
                ):
                    raise ValueError("Unexpected public catalog key")
                params = entries[m]["creation_info"]["provenance"]["parameters"]
                yield dict(
                    sample=sample,
                    id=sid,
                    um=tgt["resolution_um"],
                    source_mesh=m,
                    transform=json.loads(params["affine-matrix"]),
                    old_revision=params["commit"],
                    channels=[
                        k
                        for k, r in lab["creation_info"]["arrays"].items()
                        if k in ("inklabels", "supervision", "validation") and r.get("published")
                    ],
                    validity_listed="mapping_validity" in lab["creation_info"]["arrays"],
                    target_mesh=t,
                    source_render=render,
                    target_render=tr,
                    labels=lp,
                    label_count=lab["properties"].get("labelled_px"),
                    date=entries[m]["properties"]["superseded_by"].get("retain_until"),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download", action="store_true", help="Fetch public metadata.json into a new local file"
    )
    args = parser.parse_args()
    path = HOME / "catalog.json.gz"
    if args.download:
        download(path)
    items = check(list(records(catalog(path))))
    (HOME / "pairs.json").write_text(json.dumps(items, indent=2) + "\n", encoding="utf8")
    for index, item in enumerate(items):
        print(index, item["sample"], item["id"], item["um"], item["label_count"], item["date"])
