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
