# Hyperbolic graph layouts

This repository distributes sparse graph and physical wire layouts for the
two-dimensional {4,5} tessellation and three-dimensional {4,3,5} honeycomb.

| Dataset | Layouts | Contents |
| --- | --- | --- |
| [2D](2D/README.md) | 25 layered GIG cutoffs, up to 282,131 vertices | Vertex adjacency, wire junctions, slot maps, layout metadata, four-size magnetic-response tables and replays, collapse fit, and reproduction code |
| [3D](3D/README.md) | 21 cutoffs, up to 55,697 vertices | Vertex adjacency, wire junctions, geometry and slot maps, numerical tables, original run inputs and checkpoints, and scripts for validation, solver replay, and figures |

The square vertex adjacency and rectangular wire-junction matrix use different
indices. See each dataset's README for its matrix and coordinate conventions.
Install each dataset's dependencies in its own environment.

## Citation and credits

Mehmet Dede, Guilherme Delfino, André L.G. Mudry, Junseok Oh,
Andrew P. Higginbotham, Christopher Mudry, and Claudio Chamon.
*Graph-based emulation of $d$-dimensional curved spaces with superconducting arrays*.
[arXiv:2605.28942](https://arxiv.org/abs/2605.28942) (2026).

Mehmet Dede and Guilherme Delfino contributed equally to this work.

## 3D results

- [Data and commands](3D/README.md), [collaborator handoff](3D/HANDOFF.md), and [layout manifest](3D/metadata/layout_manifest.csv).
- At 55,697 vertices the archived maximum wire span is 27,898 µm, measured between the first and last intended junctions. The maximum elementary plaquette area is 1.052590 mm². See the handoff for comparisons with the manuscript's rounded values.

## 2D magnetic-response reproduction

From the repository root, run `python3 2D/scripts/reproduce.py` after
installing the 2D requirements. This generates all four curves
(`N=10,001`, `100,711`, `191,421`, `282,131`) and the fitted collapse inset.
Run `python3 2D/scripts/validate.py` to check table coverage and fit provenance.
See the [2D README](2D/README.md#reproducing-the-four-size-magnetic-response-figure)
for commands, per-mass replay data for all four sizes, and fit provenance.
The 2D layouts use the layered grid intersection graph (GIG) order with
1 µm wire pitch and no unintended wire intersections. The largest system
has a 64,383 µm maximum wire span and a 0.064383 mm² largest elementary
plaquette. Run `python3 2D/scripts/verify_tessellation.py` for an independent
geometry and wiring audit.

The large dense 2D wire array and raw 3D Green matrices are omitted. The 2D
sparse matrices and the 3D solver inputs and replay commands are included.

See [CONTENTS.txt](CONTENTS.txt) for every file in the distribution. Before
making the repository public, choose licenses for the code and data with the
authors.
