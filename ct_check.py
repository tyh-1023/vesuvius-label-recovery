"""Local CT agreement diagnostic, independent of the geometry solver."""

import csv

import numpy as np
from scipy.signal import correlate

from ct_chunks import read
from legacy import ROOT, load


def running_sum(a, shape):
    """For each valid window, its sum in O(voxels) time."""
    for i, n in enumerate(shape):
        b = np.cumsum(a, axis=i, dtype=np.float64)
        src = [slice(None)] * a.ndim
        src[i] = slice(n - 1, None)
        a = b[tuple(src)].copy()
        src[i] = slice(None, -n)
        dst = [slice(None)] * a.ndim
        dst[i] = slice(1, None)
        a[tuple(dst)] -= b[tuple(src)]
    return a


def ncc(target, template):
    a = target.astype(np.float64)
    t = template.astype(np.float64) - template.mean()
    numerator = correlate(a, t, mode="valid", method="fft")
    energy = running_sum(a * a, t.shape) - running_sum(a, t.shape) ** 2 / t.size
    denominator = np.sqrt(np.maximum(energy, 0.0) * np.sum(t * t))
    return np.divide(numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def compare(row, patch=15, search=16, z=3):
    source, (y, x) = read(row, "source")
    target, (yy, xx) = read(row, "target")
    mid = len(source) // 2
    template = source[mid - z : mid + z + 1, y - patch : y + patch + 1, x - patch : x + patch + 1]
    width = patch + search
    window = target[:, yy - width : yy + width + 1, xx - width : xx + width + 1]
    score = ncc(window, template)
    k, i, j = np.unravel_index(score.argmax(), score.shape)
    centered = float(score[:, search, search].max())
    offset = np.array([i, j]) - search
    prediction = np.array(row["prediction"])
    match = np.rint(prediction) + offset
    peak = float(score[k, i, j])
    boundary = bool(any(abs(offset) == search) or k in (0, len(score) - 1))
    supported = bool(peak >= 0.6 and not boundary)
    return dict(
        index=row["index"],
        source_y=row["source"][0],
        source_x=row["source"][1],
        predicted_y=prediction[0],
        predicted_x=prediction[1],
        center_ncc=round(centered, 4),
        peak_ncc=round(peak, 4),
        dz=int(k + z - len(target) // 2),
        predicted_depth=row["depth"],
        boundary=boundary,
        supported=supported,
        dy=int(offset[0]),
        dx=int(offset[1]),
        delta=round(float(np.linalg.norm(match - prediction)), 4),
        resize_delta=round(float(np.linalg.norm(match - row["resize"])), 4),
        identity_delta=round(float(np.linalg.norm(match - row["source"])), 4),
    )


def stats(results):
    valid = [r for r in results if r["supported"]]
    print(len(results), "labelled windows,", len(valid), "supported peaks")
    if valid:
        for key in ("center_ncc", "peak_ncc", "delta", "resize_delta", "identity_delta"):
            print(
                key, "median, p95", np.round(np.percentile([r[key] for r in valid], [50, 95]), 4)
            )
    return valid


if __name__ == "__main__":
    data = [
        compare(anchor)
        for selection in load(ROOT / "anchors.json")
        for anchor in selection["anchors"]
    ]
    with (ROOT / "ct_check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    stats(data)
