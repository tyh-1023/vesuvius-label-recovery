"""Regenerate the benchmark plot and totals from the three tabular outputs."""

import csv
import html
from statistics import median

from legacy import ROOT, load


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def report():
    records = load(ROOT / "pairs.json")
    dense = read_csv("geometry.csv")
    controls = read_csv("ct_control.csv")
    peaks = read_csv("ct_check.csv")
    planned = load(ROOT / "anchors.json")
    if len(planned) != len(records) or len(controls) != len(peaks):
        raise ValueError("Inconsistent row counts")

    def stat(rows, col):
        return median(float(r[col]) for r in rows)

    def total(rows, col):
        return sum(int(r[col]) for r in rows)

    supported = [r for r in peaks if r["supported"] == "True"]
    print("Geometry verified for", len(dense), "of", len(records))
    for label in [
        "vertices",
        "common_valid",
        "mask_disagreements",
        "archived_mesh_bytes",
        "normalized_mesh_bytes",
    ]:
        print(label, total(dense, label))
    print("Maximum XYZ distance", max(float(r["max_voxels"]) for r in dense))
    for label in ["total", "accepted", "eligible"]:
        print(label, total(planned, label))
    print("Supported local peaks", len(supported), "of", len(peaks))
    for label in ["delta", "resize_delta", "identity_delta"]:
        print(label, stat(supported, label))
    for label in ["identity", "resize"]:
        differences = [float(r["geometry"]) - float(r[label]) for r in controls]
        print(
            label,
            "wins ties losses",
            sum(d > 0 for d in differences),
            differences.count(0),
            sum(d < 0 for d in differences),
        )
    groups = [
        ("identity", "Same pixel", "#9f432c"),
        ("resize", "Scaled", "#345e98"),
        ("geometry", "Projected", "#026657"),
    ]
    styles = "<style>text{font-family:Arial,sans-serif;fill:#18212f;font-size:14px}.title{font-size:24px;font-weight:bold}.stat{font-size:20px;font-weight:bold}.foot{font-size:13px;fill:#405266}</style>"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="744" viewBox="0 0 980 744">',
        "<title>CT agreement after coordinate transfer by segment</title>",
        '<rect width="980" height="744" fill="white"/>',
        styles,
    ]

    def label(x, y, s, kind="", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" class="{kind}" text-anchor="{anchor}">{html.escape(str(s))}</text>'
        )

    label(32, 42, "Do the old ink locations still match the new CT render?", "title")
    label(
        32,
        69,
        f"{len(controls)} paired windows. Median normalized correlation at fixed row and column. Higher is better.",
        "foot",
    )
    for j, (key, title, color) in enumerate(groups):
        x = 38 + j * 315
        svg.append(f'<rect x="{x}" y="90" width="12" height="36" fill="{color}"/>')
        label(x + 23, 104, title)
        label(x + 23, 126, f"{stat(controls,key):.4f}", "stat")
    to_x = lambda v: round(400 + 528 * v, 2)
    for tick in [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        x = to_x(tick)
        svg.append(f'<line x1="{x}" x2="{x}" y1="169" y2="659" stroke="#dce1e6"/>')
        label(x, 161, f"{tick:.1f}", "foot", "middle")
    for i, r in enumerate(records):
        part = [row for row in controls if int(row["index"]) == i]
        y = 183 + i * 30
        label(32, y + 4, r["sample"])
        label(153, y + 4, r["id"], "foot")
        for j, (key, title, color) in enumerate(groups):
            x = to_x(stat(part, key))
            v = y + (j - 1) * 7
            svg.append(
                f'<line x1="{to_x(0)}" x2="{x}" y1="{v}" y2="{v}" stroke="{color}" stroke-width="4"/>'
            )
            svg.append(f'<circle cx="{x}" cy="{v}" r="3" fill="{color}"/>')
    label(
        32,
        687,
        "Each row shows three deterministic interior ink windows. All methods have identical through-depth search bounds.",
        "foot",
    )
    label(
        32,
        712,
        "Data from Vesuvius Challenge, CT Scans of Herculaneum Papyri. Agreement measures local registration only.",
        "foot",
    )
    svg.append("</svg>")
    (ROOT / "agreement.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report()
