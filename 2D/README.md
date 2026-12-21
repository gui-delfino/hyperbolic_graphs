# 2D layouts and matrix conventions

This dataset uses the compact layered grid intersection graph (GIG) layout of the {4,5} hyperbolic lattice. Each graph vertex represents one wire. The lattice pitch is $1\,\mu\mathrm{m}$. Every exported matrix is a SciPy CSR `.npz` file with `uint8` entries.

## Layouts used in the magnetic-response figure

| Layout ID | $R$ | Vertices | Edges | Boundary | $\rho_-$ | Longest wire (µm) | Largest face (mm²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N10001_R8p515` | 8.515 | 10,001 | 15,605 | 6,175 | 7.5455501 | 2,543 | 0.002543 |
| `N100711_R10p823` | 10.823 | 100,711 | 157,275 | 62,230 | 9.8640866 | 23,669 | 0.023668 |
| `N191421_R11p4701` | 11.4701 | 191,421 | 299,175 | 118,290 | 10.5131544 | 41,370 | 0.041369 |
| `N282131_R11p8584` | 11.8584 | 282,131 | 440,600 | 174,340 | 10.8927989 | 64,383 | 0.064383 |

The layout ID is the shared suffix of its matrix and wire-order filenames. Each graph edge is counted once per junction. A wire spans its first and last junctions. The last row is the largest complete disk in this ordering with every span below 64,400 µm. The next shell gives 282,211 vertices and a 64,439 µm span.

## Reproducing the four-size magnetic-response figure

The [example figures](source/packed_hyperbolic_standalone/example_figures/) are generated from the bundled GIG tables. The rendering code specifies figure dimensions, fonts, axis labels, legends, markers and the fitted collapse inset.

| PDF | Data |
|---|---|
| [zero_field_witten.pdf](source/packed_hyperbolic_standalone/example_figures/zero_field_witten.pdf) | Continuum expression and lattice correction with 10,001 and 282,131 vertices only |
| [R_delta_vs_B.pdf](source/packed_hyperbolic_standalone/example_figures/R_delta_vs_B.pdf) | All four rows above with the dimensionless collapse inset |
| [B_c_vs_radius_and_size.pdf](source/packed_hyperbolic_standalone/example_figures/B_c_vs_radius_and_size.pdf) | Verified negative boundary pairs at 22 radii, up to $R=11.8584$ |

Run these commands from the directory containing `2D/`.

```sh
python3 -m pip install -r 2D/source/packed_hyperbolic_standalone/requirements.txt
python3 2D/scripts/reproduce.py
python3 2D/scripts/validate.py
python3 -m unittest discover -s 2D/tests -v
```

The plotting command uses the saved GIG tables and writes PDFs, SVGs, PNGs and fit data to `2D/figures/`. It also updates the plot tables under `2D/data/`. Use `--results` to supply a directory with all four magnetic response tables. The Witten and threshold panels use the bundled tables unless the corresponding files are also supplied.

### Numerical inputs and provenance

The package data are under `source/packed_hyperbolic_standalone/packed_hyperbolic/data/`. The four magnetic curves share a 0.5 nT first nonzero field and a zero-field baseline. Each grid stops below the first zero of a bond weight. The last points are separate from the sign thresholds.

| Vertices | Response table | Positive fields | Last field (nT) |
|---:|---|---:|---:|
| 10,001 | `shift_N10001.csv` | 26 | 232 |
| 100,711 | `shift_N100711.csv` | 15 | 24.6 |
| 191,421 | `shift_N191421.csv` | 12 | 13.1 |
| 282,131 | `shift_N282131.csv` | 11 | 8.5 |

At each field, $R_N(\mathcal B)$ is the maximum absolute fractional change of $\Delta$ from zero field over 17 sampled values of $m^2/J$ in $[0,4]$. The estimator uses 512 stratified boundary sources, seed 20261206 and all other boundary targets. The paired jackknife removes the same source at both fields and repeats the maximization after every deletion.

- [data/magnetic_max_relative_shift.csv](data/magnetic_max_relative_shift.csv) contains all four curves, errors, maximizing masses, sample counts and collapse coordinates.
- [data/collapse_fit.json](data/collapse_fit.json) records the fitted parameters, covariance estimate, field ranges, units and input checksums.
- [data/collapse_inset.csv](data/collapse_inset.csv) supplies the inset coordinates.
- [data/replays/](data/replays/) contains all four systems' per-mass fits, zero-field fits, shift tables and metadata. Every response table can be traced to these fits and the exact GIG graph and slot checksums.

The inset plots the response against $(a^2\mathcal B/\Phi_0)^2N^{2\alpha}$ with $a=1\,\mu\mathrm m$, $\mathcal B$ in tesla and $\Phi_0=h/(2e)$. The weighted nonlinear fit to the 64 positive-field rows gives $\alpha=1.028197\pm0.001701$. The model fixes the power of the field at two. The fit covariance is multiplied by the larger of unity and reduced chi-square. The uncertainty is a local fit diagnostic because different fields reuse the same sources.

The threshold panel plots verified upper witnesses at $m^2/J=4$. The [threshold table](source/packed_hyperbolic_standalone/packed_hyperbolic/data/thresholds.csv) separately lists the guaranteed positive interval for all boundary pairs and every $0\le m^2/J\le4$. The [method notes](source/packed_hyperbolic_standalone/THRESHOLD_METHOD.txt) describe the checks.

### Replaying the solver runs

For a fresh calculation, use a C++17 compiler and run from `2D/source/packed_hyperbolic_standalone/`.

```sh
python3 -m packed_hyperbolic recompute --system-size 10001 --output replay
python3 -m packed_hyperbolic recompute --system-size 100711 --output replay
python3 -m packed_hyperbolic recompute --system-size 191421 --output replay
python3 -m packed_hyperbolic recompute --system-size 282131 --output replay
```

The solver uses sparse factors and individual source columns without forming a dense covariance matrix. The arguments `--sources` and `--first-fields` reduce the workload for diagnostics. Only the full source sample and field grid reproduce the archived series.

To archive a complete four-system rerun and update the canonical plot tables, run `python3 2D/scripts/sync_replays.py --results /path/to/replay` from the repository root, followed by the reproduction and validation commands. The synchronization command checks the graph and slot checksums, all 17 masses, all fields, and 512 sources before copying the replay files. It also writes [data/replays/replay_manifest.json](data/replays/replay_manifest.json).

## Two different matrices

The files contain two matrix types. They describe the same layout and use different indices.

### 1. Square vertex-adjacency matrix $A$

`matrices/A_vertex_N<N>_R<R>.npz` is an $N\times N$ graph adjacency matrix. Its row and column indices are graph vertex IDs $0,\ldots,N-1$. $A_{uv}=1$ exactly when vertices $u$ and $v$ are joined by an intended wire junction. Otherwise $A_{uv}=0$. The matrix is symmetric, has a zero diagonal, and stores no edge weights. Each undirected edge occurs twice in CSR storage, once in each direction. Thus `A.nnz = 2 E` when the graph has $E$ undirected edges.

### 2. Rectangular wire-junction matrix $J$

`matrices/J_wire_N<N>_R<R>.npz` is an $n_h\times n_v$ matrix, where $n_h+n_v=N$. Rows index horizontal wire slots, and columns index vertical wire slots. $J_{ij}=1$ exactly when the two wires at those slots have an intended junction. This matrix has wire slots on both axes.

`layouts/wire_order_N<N>_R<R>.npz` maps the rows and columns of $J$ back to graph vertex IDs.

- `row_vertex_ids[i]` is the graph vertex represented by row $i$ of $J$.
- `column_vertex_ids[j]` is the graph vertex represented by column $j$ of $J$.

The slot indices are zero-based and ordered by physical position. Consecutive slots are separated by $1\,\mu\mathrm{m}$. Each family is compactified independently, so its first retained slot is zero.

## Vertex ordering and radial cutoffs

Vertex IDs use the canonical order in the supplied reference graph. A cutoff retains the first $N$ vertices, so smaller layouts are prefixes of the reference ordering and keep the same ordering. The `edges` array in `source/packed_hyperbolic_standalone/packed_hyperbolic/data/reference_graph.npz` lists each undirected graph edge once as a pair of zero-based vertex IDs. It is the edge-list source used to build $A$.

`R` in a filename is the input radial cutoff $\rho_{\mathrm{cut}}$. The outermost retained shell radius $\rho_{\max}$ can be slightly below that cutoff. The boundary is selected by retaining complete outer shells so the boundary population is as close as possible to $61.8\%$ of all vertices. `rho_minus` in the metadata is the smallest shell radius included in that selected boundary.

The full GIG order uses ordinary graph distance from exposed vertex 158889. Within a distance layer, the wires follow the viewing angle in the Klein disk, reversed for the vertical family. The validation script reconstructs both orders on the 282,131-site reference disk and checks them against the saved slots. Smaller disks inherit the relative order, with gaps closed in each family separately. The physical disk remains centred at vertex 0.

## Files and sizes

The [layout manifest](metadata/layout_manifest.csv) and [layouts.json](metadata/layouts.json) cover 25 GIG cutoffs: 22 with sign-threshold certificates, including the four response sizes, plus supplementary matrix exports with 50,046, 54,986 and 99,981 vertices. All exports inherit the same layered GIG order. Each record gives the cutoff, shell radii, boundary count, wire counts, edge count, matrix paths and longest span.

## Loading the matrices

From `2D/` use the following code.

```python
import numpy as np
from scipy.sparse import load_npz

A = load_npz("matrices/A_vertex_N282131_R11p8584.npz")
J = load_npz("matrices/J_wire_N282131_R11p8584.npz")
with np.load("layouts/wire_order_N282131_R11p8584.npz") as order:
    horizontal_vertex_ids = order["row_vertex_ids"]
    vertical_vertex_ids = order["column_vertex_ids"]
assert A.shape == (282131, 282131) and A.nnz == 881200
assert J.shape == (141151, 140980) and J.nnz == 440600
```

## Rebuilding the exports

Run `python3 2D/scripts/build_matrices.py` from the directory containing `2D/`. It rebuilds the sparse matrices, wire maps and metadata using only the bundled reference graph and cutoff table.

## Bundled matrix naming

- `A_vertex_N..._R....npz` stores the symmetric adjacency over graph vertices.
- `J_wire_N..._R....npz` stores the rectangular junction matrix.
- `wire_order_N..._R....npz` maps row and column indices to vertex IDs.

The standalone package also contains the largest junction matrix as `R11p8584_matrix_csr.npz`. Keep this array sparse. A dense uint8 copy would require about 19.9 GB.

## Independent geometry and wiring checks

Run `python3 2D/scripts/verify_tessellation.py` from the repository root. It checks regular hyperbolic edge lengths, square corner angles, the five-neighbor geometry, every exported induced adjacency, the exact A/J index mapping, the one-micrometre pitch, and the absence of unintended wire intersections. It writes [metadata/geometry_validation.json](metadata/geometry_validation.json). The cutoff boundary can have degrees below five because exterior neighbors have been removed.

All wire spans are measured between the first and last intended junctions. Plaquette areas refer to elementary four-edge loops; they are not maxima over arbitrary cycles. At 282,131 vertices the longest span is 64,383 µm and the largest elementary rectangle has area 64,383 µm² = 0.064383 mm². These are idealized centerline-layout measurements.
