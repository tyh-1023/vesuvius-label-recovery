# Recovering Vesuvius ink labels on revised CT renders

This standalone research utility reads a requested window of the current `-t2` render grid and returns the corresponding 20260918 ink, supervision and available validation labels. It can also write the historical XYZ grid as a TIFXYZ directory. Both operations work without the archived dense mesh, the old render or its header after the compact catalog record has been saved.

[Villa issue 3159](https://github.com/ScrollPrize/villa/issues/3159) reported that 16 public label sets point to superseded renders. The December catalog lists retention dates of 9 or 14 February 2027 for the old meshes. Those are minimum retention dates. Actual removal dates are unknown. Saving the registration parameters now makes it possible to reconstruct the geometry if those files become unavailable. Keep the normalized meshes and the annotations as well.

## What worked on the public data

The test spans PHerc0009B, PHerc0139, PHerc0500P2, PHerc0841 and PHerc1667. Every matched entry in this catalog snapshot was included.

| Measurement | Observed result |
| --- | ---: |
| Historical grids recovered | 16 of 16 |
| Validity disagreements at mesh vertices | 0 of 43,285,277 |
| XYZ positions valid on both sides | 38,354,620 |
| Largest 3D vertex discrepancy | 0.008570 voxels or less |
| Archived dense grid files | 519,436,379 bytes |
| Normalized grid files | 37,222,630 bytes |

Both file totals cover the three coordinate TIFFs and a metadata file per surface. The second path also needs the historical affine and the original label dimensions. Label data and the current mesh are required for patch extraction. The byte comparison is specific to geometry recovery.

### Agreement at 48 ink positions

Each method used the same source CT window and the same through-depth search on the target. Horizontal and vertical centers were held fixed for the primary test. A higher normalized cross-correlation indicates closer local CT texture agreement.

| Target center | Median normalized correlation |
| --- | ---: |
| Unchanged pixel coordinates | 0.30831 |
| Canvas-size scaling | 0.52937 |
| Recovered geometry projected onto the revised surface | 0.97878 |

Projection scored higher than scaling in 43 windows and tied in 5. All 48 beat unchanged coordinates. A secondary search within 16 pixels on each lateral axis around the projection gave a median distance of 0.525 pixels from the floating-point projection to the best integer match. This secondary measure is conditioned on the search window. It cannot rule out better matches outside the window.

These results measure local registration. The evaluation uses nonempty ink positions with strict geometric and tile-interior checks. Performance at seams, outside supervised areas or on unseen registrations remains unmeasured. There is no claim of improved model accuracy, new text or global annotation correctness.

## Quick start with synthetic data

Clone the repository and use a fresh 64-bit CPython 3.12 environment. The dependency list pins NumPy, SciPy, TIFF codecs and Zarr versions tested together. Other Python versions may lack binary wheels. Run commands from the repository root.

```sh
git clone https://github.com/tyh-1023/vesuvius-label-recovery.git
cd vesuvius-label-recovery
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. If PowerShell activation is disabled, use `.\.venv\Scripts\python.exe` in place of `python` below.

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python -m unittest -v
python offline_demo.py
```

After installation this example runs entirely offline. The test suite has eight offline cases and two additional cases that skip automatically without public fixtures. The demo creates a generated, translated plane, three categorical masks and a target canvas with twice the linear resolution. It reads compressed TIFFs and single-shard Zarr v3 arrays, reconstructs the historical mesh and maps the new crop back to the original labels. It checks all 192 reconstructed vertices and every pixel of all four 64 by 96 outputs against analytic expectations.

Inspect `offline-demo/restored.tifxyz` and `offline-demo/patch` after the command prints `PASS`. The patch directory contains `inklabels.tif`, `supervision.tif`, `validation.tif`, `geometry_ok.tif` and `patch.json`. Use `python offline_demo.py another-directory` to repeat with a fresh destination. The synthetic files contain no scan material.

## Run on the public data

Check the [dataset permissions](https://scrollprize.org/data#licenses) before downloading or sharing. Public data access requires internet connectivity and the selected December 2026 catalog entries. The downloader stores its inputs beside the scripts. CLI output paths are relative to the current working directory unless absolute.

```sh
python discovery.py --download
python fetch_pairs.py 5 7
python legacy.py 5 restored.tifxyz
python patches.py 7 9020 13621 revised-patch --size 256 256
python -m unittest -v
```

The commands create new output directories and refuse to replace existing ones. Row 5 should yield a 291 by 262 historical grid. The row 7 example contains 34,888 nonzero ink pixels out of 65,536. In this location the validation mask is fully set. Keep these pixels out of training.

The first download is the official [public metadata catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json). If `catalog.json.gz` is already present, use `python discovery.py` without the flag. The local catalog may be gzip compressed or plain JSON. If the live catalog changes, the script checks the selected records against a pinned digest and stops on mismatches. Anyone with a saved matching `pairs.json` can skip discovery entirely. All file references used for retrieval are restricted to the public S3 bucket. No AWS credentials are needed.

| Input snapshot | SHA-256 |
| --- | --- |
| Decompressed catalog used in this run | `0a354596fb522753a1099151794b5b86b0090317c6813d78ebc1846549238876` |
| 16 sorted records with canonical JSON encoding | `2568323b4cd9dd2d155a2714d1ed8974baadd55c94911746c0bc33c43bfd89d3` |

The label index is zero-based in the order printed by discovery. `fetch_pairs.py` without `--dense` retrieves only the compact live inputs. Row IDs are deliberately frozen to this selection. Later catalog revisions and other transforms require separate validation.

## Use from Python

```python
from patches import CropReader

reader = CropReader(7)
fields = reader.read(origin=(9020, 13621), size=(256, 256))
ink = fields["inklabels"]
reviewable = (fields["geometry_ok"] > 0) & (fields["supervision"] > 0)
if "validation" in fields:
    reviewable &= fields["validation"] == 0
```

Reuse the reader across patches on the same pair. Pixel order is row, column, with the origin at the top left of the level-zero target image. Each side can be up to 2,048 pixels. For the CLI the first two coordinates specify the top-left pixel. Its output contains one uint8 TIFF per plane, `geometry_ok.tif` and `patch.json` with provenance, target origin, shape and thresholds. No intensity data are needed to generate these labels.

Nearest-neighbor sampling retains categorical values and rounds ties to even. Rejected positions are zero in all outputs. Treat an absent validation plane as unknown and preserve the project's split policy. A zero ink value alone cannot establish a negative training example. The public data's optional `mapping_validity` asset was unavailable during this run and is not propagated. `geometry_ok` only checks this new projection. It provides no guarantee about a prior annotation transfer. Review original provenance and seams before training.

## How it works

1. Select only public 20260918 label records with an explicitly superseded render and exactly one corresponding superseded mesh. Require both mesh versions to share the same source and CT volume.
2. Apply the historical affine from the catalog to normalized XYZ vertices. Infer the old grid dimensions using the published label dimensions and normalized mesh scale. Reconstruct a requested vertex strip with pixel-centered bilinear resizing. An invalid corner invalidates the interpolation. The surface exporter writes strips to memory-mapped TIFFs.
3. Initialize corresponding grid coordinates from the shared topology. Fit the source 3D position to the target bilinear cells by five bounded Gauss-Newton steps. Track the closest valid iterate. Reject absent vertices and singular cells.
4. For patch extraction, reverse the direction and query from each target pixel. Reject positions outside the domain, either projection exceeding 30 micrometers in 3D distance, or round-trip drift above 1.5 pixels. Pull all categorical layers from the same accepted nearest source pixel.

The geometric assumptions are specific to this matched cohort. Sharp folds or close adjacent sheets can give ambiguous projections despite small residuals. Use the upstream [TIFXYZ label transfer package](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/tifxyz_label_transfer) for its supported general mesh transfer workflows. This independent implementation only handles the pinned full-frame pairs. The historical [QuadSurface implementation](https://github.com/ScrollPrize/villa/blob/d9a472ea2f50d9ce4ce56303cc1d682d962490d9/volume-cartographer/core/src/QuadSurface.cpp) provides context for the geometry conventions. The archive itself supplies the numerical reference.

## Reproduce the full benchmarks

The validation path additionally downloads the historical references. It depends on their continued availability. On this snapshot the local study, downloaded data, examples, and a small environment overlay occupied less than 700 MB in total. A new Python environment has additional space requirements. Run discovery above before requesting the 16 rows.

```sh
python fetch_pairs.py 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --dense
python verify_geometry.py
python anchors.py
python ct_chunks.py
python ct_check.py
python ct_control.py --fetch
python report.py
python review.py
python -m unittest -v
```

The dense check streams the archive by rows and records counts and 3D errors in `geometry.csv`. The local sampling plan is saved as `anchors.json` before intensities are read.

Open `review-local.html` locally to inspect all 48 paired CT windows with linked depth control and an optional shared contrast stretch. The viewer verifies the scores against the fixed-position control table before writing the file. It embeds derived scan data. Keep the generated page separate from the source archive.

For each label plane, the sampler takes up to 24 evenly spaced occupied blocks from the CRC-checked shard index, then up to 96 evenly spaced nonzero ink pixels in row-major order per block. Of 32,812 sampled points, 32,767 passed the geometry checks. The single-tile margin requirements left 4,164 eligible points. Three evenly spaced positions from each segment's eligible list formed the fixed 48-window sample.

The source template contains 7 depth planes of 31 by 31 pixels. The primary control in `ct_control.csv` uses the best through-depth correlation for each method with equal search bounds and no lateral adjustment. Target crops can straddle tiles. Source and target are uncompressed public level-zero render windows except for one Blosc-encoded source series. This is an evaluation on CT renders, without manual anatomical ground truth.

The optional local diagnostic in `ct_check.csv` also searches horizontally and vertically. A peak must be off the search boundary and have correlation at least 0.6. All 48 met both conditions. The signed depth output uses the tangent cross product. The renderers' flipped-normal convention reverses the sign relative to a z-index shift. `report.py` prints totals and creates `agreement.svg`. Ten tests cover geometry, failure paths, label masks, export, shard checksums and correlation. Data-dependent tests skip when the relevant public files are absent.

## License, data and attribution

The original software and documentation are available under the [MIT License](LICENSE). This independent tool was developed with substantial AI assistance from OpenAI Codex for implementation, benchmark execution and documentation. It is unaffiliated with the Vesuvius Challenge team. The problem report, upstream transfer software and historical geometry implementation are linked above. No code was submitted to the upstream repository.

Data credit goes to Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, [Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite). The public source data are subject to the [project's terms](https://scrollprize.org/data#licenses), including [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) where applicable. Recovered meshes and transferred annotations are derived material. Keep their attribution and applicable data terms attached when using or sharing them.

The [project data terms](https://scrollprize.org/data#licenses) apply separately to source datasets and derived scan products. This repository contains code, documentation, generated-example instructions and aggregate numerical measurements. Raw catalog records, scan data, label arrays, per-window reports, rendered images and derived meshes stay outside the distribution.
