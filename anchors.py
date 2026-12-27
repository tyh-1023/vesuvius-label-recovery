"""Select a reproducible set of nonzero ink points before reading CT intensities."""

import json

import numpy as np

from labels import points, subset
from legacy import ROOT, load
from migration import PairMap


def choose(i):
    mapping = PairMap(i)
    a = points(mapping.root)
    q, ok, rt, depth = mapping.checked(a)
    resized = (a + 0.5) * mapping.new_pixels / mapping.old_pixels - 0.5
    inner = ok.copy()
    for coord, margin, dims in ((a, 17, mapping.old_pixels), (q, 34, mapping.new_pixels)):
        xy = np.rint(coord).astype(int)
        inner &= np.all(
            (xy % 128 >= margin)
            & (xy % 128 < 128 - margin)
            & (xy >= margin)
            & (xy < dims - margin),
            axis=1,
        )
    indices = subset(np.flatnonzero(inner), 3)
    data = [
        dict(
            index=i,
            source=a[k].tolist(),
            prediction=q[k].round(5).tolist(),
            resize=resized[k].round(5).tolist(),
            depth=round(depth[k], 5),
        )
        for k in indices
    ]
    return dict(total=len(a), accepted=int(ok.sum()), eligible=int(inner.sum()), anchors=data)


if __name__ == "__main__":
    selections = [choose(i) for i, _ in enumerate(load(ROOT / "pairs.json"))]
    for i, row in enumerate(selections):
        print(i, row["total"], row["accepted"], row["eligible"], len(row["anchors"]))
    (ROOT / "anchors.json").write_text(json.dumps(selections, indent=2) + "\n", encoding="utf-8")
