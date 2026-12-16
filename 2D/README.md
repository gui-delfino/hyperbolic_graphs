# 2D layouts and matrix conventions

This directory contains sparse matrices for 2D layouts from the packed {4,5} hyperbolic graph family. Every exported matrix is a SciPy CSR `.npz` file with `uint8` entries. The lattice pitch is $1\,\mu\mathrm{m}$.

## Layouts used in the magnetic-response figure

| Layout ID | $R$ | Vertices | Edges | Boundary | $\rho_-$ | Longest wire (µm) | Largest face (mm²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N10001_R8p515` | 8.515 | 10,001 | 15,605 | 6,175 | 7.5455501 | 3,335 | 0.006660 |
| `N54986_R10p2271165567` | 10.2271165567 | 54,986 | 85,865 | 33,975 | 9.2682872 | 24,886 | 0.049772 |
| `N99981_R10p8172677369` | 10.8172677369 | 99,981 | 156,155 | 61,780 | 9.8544172 | 44,451 | 0.088902 |
| `N140011_R11p1546` | 11.1546 | 140,011 | 218,465 | 86,545 | 10.1954615 | 64,373 | 0.114794 |

The layout IDs are the shared suffixes of the matrix and wire-order filenames. Edges are counted once per junction. The longest wire is measured between its first and last intended junctions. The largest face is the maximum physical area of an elementary square in the packed wire layout. The [layout manifest](metadata/layout_manifest.csv) lists the full set of exported cutoffs.

## Reproducing the four-size magnetic-response figure

From the repository root:

```sh
python3 -m pip install -r 2D/source/packed_hyperbolic_standalone/requirements.txt
python3 2D/scripts/reproduce.py
python3 2D/scripts/validate.py
python3 -m unittest discover -s 2D/tests -v
```

The plotting command uses **all four sizes** in the table above and generates
`2D/figures/R_delta_vs_B.pdf` and `.png`, including the dimensionless collapse
inset. The `figures/` directory contains generated outputs and is excluded
from version control. The original package command also generates the
corrected figure:

```sh
cd 2D/source/packed_hyperbolic_standalone
python3 -m packed_hyperbolic plots --output figures
```

No magnetic-response curve is silently omitted if its input is missing.
The zero-field comparison remains a two-size comparison; the magnetic-response
figure is a distinct four-size comparison.

### Numerical inputs and provenance

| Vertices | Response table under `source/packed_hyperbolic_standalone/packed_hyperbolic/data/` | Provenance |
| ---: | --- | --- |
| 10,001 | `shift_N10001.csv` | Original archived table |
| 54,986 | `shift_N54986.csv` | Fresh solver replay, 17 masses and 512 sources |
| 99,981 | `shift_N99981.csv` | Fresh solver replay, 17 masses and 512 sources |
| 140,011 | `shift_N140011.csv` | Original archived table |

The intermediate sizes are exact radial prefixes of the bundled reference
graph, with the corresponding compactified wire layouts. They are **not**
relabelled versions of the older 50,046- or 59,736-vertex datasets.
The original intermediate-run tables were stored in temporary directories
and were not in the public archive. The replacement runs use explicitly
documented conservative field grids; they do not recover every original
near-crossover point or reproduce the old figure byte for byte.

The observable is
`R_N(B) = max_m |[Delta_N(m^2,B)-Delta_N(m^2,0)]/Delta_N(m^2,0)|`,
where the maximum is over the **17 sampled masses** in `[0,4]`, not a
certified continuous-mass optimization. Positive outcome/Green-function
values and sparse-factor positivity are checked during replay.

- [data/magnetic_max_relative_shift.csv](data/magnetic_max_relative_shift.csv):
  all four curves, with source-jackknife errors, maximizing sampled mass,
  source count, mass count, and collapse coordinate.
- [data/collapse_fit.json](data/collapse_fit.json): fitted exponent, prefactor,
  covariance diagnostic, fit range, units, and SHA-256 input checksums.
- [data/collapse_inset.csv](data/collapse_inset.csv): the plotted collapse rows.
- [data/replays/](data/replays/): intermediate per-mass fits, zero-field fits,
  response tables, and exact field/mass/source metadata.

The current tables give `alpha = 1.239331 +/- 0.017520` (63 positive-field
points), consistent with the manuscript's earlier `1.238 +/- 0.017`.
The exponent is fitted from the tables on every reproduction, not hard-coded
to the manuscript value. The figure rounds the new result to `1.239 +/- 0.018`.

The inset abscissa is `(a^2 B / Phi0)^2 N^(2 alpha)`, with `a = 1 micrometre`,
`B = B_nT * 1e-9 tesla`, and `Phi0 = h/(2e)` in webers. This uses the
**pitch-squared reference area**, not the maximum physical plaquette area.
Fitting uses weighted nonlinear least squares to
`R_N = gamma (a^2 B/Phi0)^2 N^(2 alpha)`. Reported parameter errors come from
the local fit covariance, enlarged by `max(1, chi-square/dof)`. They do not
account for all correlations between fields sharing source samples and
should not be interpreted as a full bootstrap confidence interval.

### Replaying the intermediate solver runs

Run from `2D/source/packed_hyperbolic_standalone/`:

```sh
python3 -m packed_hyperbolic recompute --system-size 54986 --output replay
python3 -m packed_hyperbolic recompute --system-size 99981 --output replay
```

Each command uses the exact bundled layout, all nonself boundary targets,
512 stratified boundary sources with seed `20261206`, and the 17-mass grid.
The replay metadata records the source IDs, reference-graph checksum,
phase diagnostics, and positive-field range. For these intermediate sizes,
the range is conservatively limited to strictly positive cosine weights
with exterior Dirichlet pinning. It is not an estimate of the actual
sign-change crossover.

The CLI also accepts `--sources` and `--first-fields` for diagnostics;
reduced runs do not reproduce the archived full-sampling uncertainties.
To plot a complete custom set, place all four `shift_N*.csv` files in one
directory and pass `--results` to `2D/scripts/reproduce.py`.

The replayed `N=10,001`, `B=0.5 nT` maximum shift agrees with the original
archive within `1.4e-15` in absolute response, checking compatibility
between the replay solver and the endpoint tables.

## Two different matrices

The files contain two matrix types. They describe the same layout but are not interchangeable.

### 1. Square vertex-adjacency matrix $A$

`matrices/A_vertex_N<N>_R<R>.npz` is an $N\times N$ graph adjacency matrix. Its row and column indices are graph vertex IDs $0,\ldots,N-1$. $A_{uv}=1$ exactly when vertices $u$ and $v$ are joined by an intended wire junction; otherwise $A_{uv}=0$. The matrix is symmetric, has a zero diagonal, and stores no edge weights. Each undirected edge occurs twice in CSR storage, once in each direction. Thus `A.nnz = 2 E` when the graph has $E$ undirected edges.

### 2. Rectangular wire-junction matrix $J$

`matrices/J_wire_N<N>_R<R>.npz` is an $n_h\times n_v$ matrix, where $n_h+n_v=N$. Rows index horizontal wire slots, and columns index vertical wire slots. $J_{ij}=1$ exactly when the two wires at those slots have an intended junction. This matrix is rectangular and is not the square graph adjacency matrix.

`layouts/wire_order_N<N>_R<R>.npz` maps the rows and columns of $J$ back to graph vertex IDs:

- `row_vertex_ids[i]` is the graph vertex represented by row $i$ of $J$.
- `column_vertex_ids[j]` is the graph vertex represented by column $j$ of $J$.

The slot indices are zero-based and ordered by physical position. Consecutive slots are separated by $1\,\mu\mathrm{m}$. Each family is compactified independently, so its first retained slot is zero.

## Vertex ordering and radial cutoffs

Vertex IDs use the canonical order in the supplied reference graph. A cutoff retains the first $N$ vertices, so smaller layouts are prefixes of the reference ordering and keep the same ordering. The `edges` array in `source/packed_hyperbolic_standalone/packed_hyperbolic/data/reference_graph.npz` lists each undirected graph edge once as a pair of zero-based vertex IDs; it is the edge-list source used to build $A$.

`R` in a filename is the input radial cutoff $\rho_{\mathrm{cut}}$. The outermost retained shell radius $\rho_{\max}$ can be slightly below that cutoff. The boundary is selected by retaining complete outer shells so the boundary population is as close as possible to $61.8\%$ of all vertices. `rho_minus` in the metadata is the smallest shell radius included in that selected boundary.

## Files and sizes

`metadata/layouts.json` records, for every exported cutoff, the expected vertex count, $\rho_{\mathrm{cut}}$, actual $\rho_{\max}$, $\rho_-$, boundary count, horizontal and vertical wire counts, number of undirected edges, CSR nonzero counts, and longest wire length in micrometers. `metadata/layout_manifest.csv` provides the same information in tabular form.

The exports include all 16 cutoff sizes in the bundled 2D threshold table, plus the intermediate layouts used for the 2D scaling figures ($N=50{,}046$, $54{,}986$, and $99{,}981$). The exact cutoffs used for those intermediate sizes are recorded in the metadata.

The source package's dense wire-junction archive is omitted because it expands to about $4.9$ GB. Its sparse CSR representation is included. The copied verifier has been adjusted so its default matrix check validates the CSR file without requiring the dense archive; requesting the optional `--full-dense` check requires adding that archive back.

## Loading the matrices

```python
from scipy.sparse import load_npz

A = load_npz("matrices/A_vertex_N140011_R11p1546.npz")
J = load_npz("matrices/J_wire_N140011_R11p1546.npz")
with __import__("numpy").load("layouts/wire_order_N140011_R11p1546.npz") as order:
    horizontal_vertex_ids = order["row_vertex_ids"]
    vertical_vertex_ids = order["column_vertex_ids"]
```

## Rebuilding the exports

From the repository root, install the dependencies and run:

```sh
python3 -m pip install -r 2D/source/packed_hyperbolic_standalone/requirements.txt
python3 2D/scripts/build_matrices.py
```

The script reads the bundled reference graph and regenerates all sparse matrices and metadata. It does not create a dense matrix. The original 2D package README and its command-line tools are included under `source/packed_hyperbolic_standalone/`.

## Bundled matrix naming

- `A_vertex_N..._R....npz`: symmetric square adjacency over graph vertices.
- `J_wire_N..._R....npz`: rectangular horizontal-by-vertical junction matrix.
- `wire_order_N..._R....npz`: row/column slot-to-vertex-ID mapping for $J$.

The older file `R11p1546_matrix_csr.npz` in the source package is the $70{,}281\times69{,}730$ rectangular wire-junction matrix for $N=140{,}011$; it is not the square vertex adjacency matrix.
