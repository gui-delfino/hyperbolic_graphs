# Hyperbolic graph layouts

This repository distributes sparse graph and physical wire layouts for the
two-dimensional {4,5} tessellation and three-dimensional {4,3,5} honeycomb.

| Dataset | Layouts | Contents |
| --- | --- | --- |
| [2D](2D/README.md) | 19 cutoffs, up to 140,011 vertices | Vertex adjacency, wire junctions, slot maps, layout metadata, and construction and analysis code |
| [3D](3D/README.md) | 9,737, 16,517, 28,937, and 55,697 vertices | Vertex adjacency, wire junctions, geometry and slot maps, numerical tables, original run inputs and checkpoints, and scripts for validation, solver replay, and figures |

The square vertex adjacency and rectangular wire-junction matrix use different
indices. See each dataset's README for its matrix and coordinate conventions.
Install each dataset's dependencies in its own environment.

## 3D results

- [Data and commands](3D/README.md), [collaborator handoff](3D/HANDOFF.md), and [layout manifest](3D/metadata/layout_manifest.csv).
- [Zero field](3D/figures/witten_3d_no_field.pdf), [magnetic response and collapse](3D/figures/max_abs_Rdelta_vs_B_with_collapse_inset_3D_updated.pdf), and [collapse using the sign-threshold fit](3D/figures/max_abs_Rdelta_vs_B_3D_threshold.pdf).
- At 55,697 vertices the archived maximum wire span is 27,898 µm, measured between the first and last intended junctions. The maximum elementary plaquette area is 1.052590 mm². See the handoff for comparisons with the manuscript's rounded values.

The large dense 2D wire array and raw 3D Green matrices are omitted. The 2D
sparse matrices and the 3D solver inputs and replay commands are included.

See [CONTENTS.txt](CONTENTS.txt) for every file in the distribution. Before
making the repository public, choose licenses for the code and data with the
authors. See [GITHUB_UPLOAD.md](GITHUB_UPLOAD.md) for setup.
