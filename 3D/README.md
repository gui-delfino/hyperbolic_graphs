# The {4,3,5} honeycomb in three dimensions

The [layout manifest](metadata/layout_manifest.csv) covers **all 21 cutoffs** from $R=5.00$ to $R=5.97$, with 7,577 to 55,697 vertices. Like the 2D dataset, every cutoff has a square vertex-adjacency matrix, a rectangular wire-junction matrix, and a wire-order map. Each 3D cutoff also has a vertex-geometry file.

All 21 devices use **one frozen wire order at $R=5.97$**. Smaller devices close gaps in the parent array without permuting the remaining wires. The table lists the four devices used in the magnetic-response figure. Both figure workflows use the same graph, wire positions, boundary, source sample and zero-field fits at each shared size.

| Layout ID | $R$ | Vertices | Edges | Boundary | $\rho_-$ | Longest wire (µm) | Largest face (mm²) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h435_N9737` | 5.10 | 9,737 | 19,056 | 8,522 | 4.1214643 | 4,985 | 0.114408 |
| `h435_N16517` | 5.35 | 16,517 | 32,916 | 14,252 | 4.3643947 | 8,449 | 0.233260 |
| `h435_N28937` | 5.65 | 28,937 | 57,756 | 25,352 | 4.6125095 | 14,803 | 0.507465 |
| `h435_N55697` | 5.97 | 55,697 | 109,716 | 48,840 | 4.9176657 | 27,898 | 1.052590 |

[Handoff and manuscript comparison](HANDOFF.md) · [Layout manifest](metadata/layout_manifest.csv) · [Run configuration](source/run_config.json) · [Fit results](data/collapse_fit.json)

## Reproduce the figures

Run all commands from the repository root with Python 3.9–3.12. The scripts use local inputs and require no network after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r 3D/source/requirements.txt
python 3D/scripts/validate.py
python 3D/scripts/reproduce.py
```

The plotter writes the zero-field dimension and magnetic response PDFs to `reproduction/3D/`. The plotter checks each marker and both ends of every error bar against the tables.

To rebuild the layouts, tables, and fits from the original run records, use the following commands. The extra validation option recomputes the 21 sign brackets.

```sh
python 3D/scripts/export_layouts.py
python 3D/scripts/export_tables.py
python 3D/scripts/fit_collapse.py
python 3D/scripts/validate.py --recertify
python 3D/scripts/reproduce.py
```

The default inset uses the response refit at full precision. Run `python 3D/scripts/reproduce.py --also-threshold` to generate a companion PDF with the same measurements rescaled using the original sign-change exponent. The following commands reproduce the rounded manuscript exponent and archived conventions separately.

```sh
python 3D/scripts/reproduce.py --inset manuscript --out rounded_exponent
python 3D/scripts/reproduce.py --inset threshold --include-h4 --out archived_conventions
```

## Load a device

Each `layout_id` joins the metadata, matrices and layout files. The figure run configuration and checkpoints cover the four devices listed above. The [threshold table](data/thresholds.csv) covers all 21 devices. Paths stored in the manifest are relative to `3D/`.

```python
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

root = Path("3D")
device = "h435_N9737"
A = load_npz(root / "matrices" / f"A_vertex_{device}.npz")
J = load_npz(root / "matrices" / f"J_wire_{device}.npz")
with np.load(root / "layouts" / f"vertices_{device}.npz", allow_pickle=False) as g:
    X, rho = g["X"], g["rho"]
    sources, targets = g["source_ids"], g["boundary_ids"]
with np.load(root / "layouts" / f"wire_order_{device}.npz", allow_pickle=False) as w:
    rows, cols = w["row_slot_to_vertex"], w["col_slot_to_vertex"]
    u, v, phase = w["edge_u"], w["edge_v"], w["phase_per_nT"]
    slots = w["slots"]
assert (A[rows][:, cols] != J).nnz == 0
assert A.nnz == 2 * J.nnz
print(A.shape, J.shape, len(sources), len(targets))
```

**Vertex graph.** `A_vertex` is symmetric binary uint8 CSR with a zero diagonal. Each intended junction contributes one undirected edge, stored twice. The hyperboloid coordinates `X` obey $X_0^2-\|\mathbf X\|^2=1$ and $\rho=\operatorname{arcosh}X_0$ in curvature-radius units. Local vertex and solver indices are zero-based and identical. `master_ids` and `solver_master_ids` map into `geometry_R6p22.npz`, a larger connectivity and coordinate cache with no wire positions.

**Boundary.** `rho_cut` is the nominal ball radius $R$ and `rho_max` is the actual outermost radius. Keep the induced ball through $R$, grouping radii rounded to seven decimals into complete shells for the boundary selection. Take the outer shells whose total fraction is nearest 0.873. The midpoint between the last interior shell and first boundary shell is `rho_minus`, called `rho_outer` in the original `geometry.csv` and `rho_cut` in the original shell and threshold files. `boundary_ids` gives the vertices with $\rho\ge\rho_-$. The four figure layouts preserve the exact target order and the 1,024 angularly distributed boundary sources in jackknife order. The other 17 layouts provide boundary vertices in local-ID order and have empty `source_ids` arrays.

**Physical array.** `J_wire` is a rectangular binary uint8 CSR indexed by physical row and column slot. Each 1 represents one intended junction. For each vertex `parity` selects the row (0) or column (1) family and `slots` gives its index within that family. `position_um` is the slot times the 1 µm pitch. The longest wire is the largest span between first and last intended junctions, excluding external leads and padding. Each `plaquettes` entry gives four local IDs in order $(r_0,r_1,c_0,c_1)$. Their physical positions give signed projected area $(r_1-r_0)(c_1-c_0)$ in µm². The reported area is the largest absolute value over elementary square faces.

## From the parent to the correlator

1. Start with `source/original/r520_followup/targeted/wire_s32943_e6_trim5.97.npz`. The upstream search optimized loop areas and trimmed the chosen candidate to $R=5.97$. This snapshot fixes both wire orders. Its SHA-256 is recorded in every manifest row.
2. Filter each parent list to the retained vertex IDs and renumber surviving slots consecutively in that order, separately for rows and columns. **Freeze the resulting positions before applying Coulomb gauge.** No wire is reordered or optimized for a smaller radius, a different mass or a different field.
3. Orient each edge `edge_u` to `edge_v` from row to column. The physical field is $\mathcal B\hat z$, perpendicular to the planar array. For centered row and column coordinates $r,c$ in µm, the raw phase per nT is $2\pi\,10^{-21}rc/\Phi_0$, with $\Phi_0=h/(2e)$ in Wb. Subtract the graph gradient that makes the edge phases divergence-free. This minimizes their squared norm while preserving each oriented loop flux. The exporter recomputes the projection on each compact ball and checks it against `phase_per_nT` in original edge order.

For $\mu=m^2/J$ and numerical field $b=\mathcal B/(1\,\mathrm{nT})$, use the fixed-reference Gaussian through **quadratic order only**. With degree $d_i$ from the unweighted graph, the connected propagator is

$$
w_{ij}=\cos(b\,a_{ij}),\qquad
K=L_w+\operatorname{diag}(12-d_i+\mu),\qquad
G=0.01\,K^{-1}.
$$

Here $a_{ij}$ is `phase_per_nT`. The weighted Laplacian has off-diagonals $-w_{ij}$ and diagonals $\sum_j w_{ij}$. The linear term changes the mean. The expansion point stays fixed. At zero field every weight equals one.

## Measurements and uncertainty

For each device and mass, the same sources and targets are used at every field. Fit **every distinct ordered source–target pair** with equal weight and a free intercept, excluding self-pairs. With $\hat n_i=\mathbf X_i/\|\mathbf X_i\|$, the distance and regression are

$$
d_\partial(s,t)=\tfrac12 e^{(\rho_s+\rho_t)/2}\|\hat n_s-\hat n_t\|,\qquad
\log G_\partial=c-\Delta\log d_\partial^2 .
$$

The zero-field solver uses symmetry to preserve the weights of all 1,024 sources. The 33 sampled masses are $\mu=j/8$ for $j=0,\ldots,32$. Match every finite-field fit to the same `layout_id` and mass at zero field. The reported maximum is a discrete estimate over this entire grid.

$$
R_\Delta(\mu,\mathcal B)=\frac{\Delta_N(\mu,\mathcal B)-\Delta_N(\mu,0)}{\Delta_N(\mu,0)},\qquad
R_N(\mathcal B)=\max_{j=0,\ldots,32}|R_\Delta(j/8,\mathcal B)|.
$$

Each `jackknife_file` includes `mu`, `Delta`, `min_G` and a `replicates` array of shape (33, 1024). Delete the same source at all masses and fields, retaining the targets. Recompute the ratio and select the maximizing mass again within each deletion. For $S=1024$ replicates $q_i$, the reported standard error is $\sqrt{(S-1)\sum_i(q_i-\bar q)^2/S}$. At all 51 positive fields the maximizing mass is $\mu=4$. All masses tie at zero, where the maximizing mass is blank.

| File in `data/` | Contents |
|---|---|
| `zero_field_scaling.csv` | All 66 fits for the two shared devices. The figure shows every other sampled mass, 17 per size. |
| `zero_field_archive_check.csv` | Earlier plotting values and signed differences for provenance only. |
| `zero_field_reference_curves.csv` | 501 points on $[0,4]$ for the continuum and lattice curves plus the optional next spatial correction. |
| `magnetic_scaling_by_mass.csv` | 1,815 fits with baselines, shifts, errors, sampled minima and replicate paths. All masses enter each maximum. |
| `magnetic_max_relative_shift.csv` | 55 size–field rows. `included_in_figure` selects 51 positive fields for the log axes. |
| `thresholds.csv` | 21 all-boundary sign brackets and negative witness pairs in master IDs. |
| `collapse_fit.json` and `collapse_inset.csv` | Both fits, uncertainties, covariance, point selection and three choices of inset coordinate. |

**Reference curves.** Write $h^2=1/\sqrt{5}$ for the lattice spacing parameter, $t=\mu/(8h^2)$ and $X=\Delta(\Delta-2)$. Use $\Delta=1+\sqrt{1+X}$. The continuum has $X=t$. The lattice correction solves $t=X+h^2X(X+2)/5$. The optional isotropic spatial correction adds $h^4(2X^3+20X^2+27X)/105$ to the right side. All three are implemented in `export_tables.py`. This extra reference curve leaves the Gaussian model unchanged.

### Field endpoints and collapse

Each series stops at the certified positive endpoint. The interval check covers every boundary pair and all $0\le\mu\le4$ from zero field through that endpoint. At the upper endpoint a specific pair is strictly negative at $\mu=4$ while the Hessian is still positive definite. The dimension fits also check the minimum of their sampled correlators directly.

| $N$ | Last positive point (nT) | Negative pair by (nT) | $R_N$ at last point |
|---:|---:|---:|---:|
| 9,737 | 10.36455 | 10.36460 | 0.787% |
| 16,517 | 5.93580 | 5.93585 | 1.190% |
| 28,937 | 2.48183 | 2.48188 | 0.844% |
| 55,697 | 1.02908 | 1.02913 | 0.645% |

**Why two exponents?** The first sign change depends on a single boundary pair. The fitted dimension reflects millions of ordered pairs. If the response were exactly quadratic and every device lost positivity at the same value of $R_N$, then substituting $\mathcal B_-\propto N^{-\alpha_-}$ into the response law would give

$$
R_N(\mathcal B_-)\propto N^{2(\alpha_{\mathrm{3D}}-\alpha_-)}.
$$

A constant endpoint response would then require equal exponents. The table shows that the response near the threshold varies by device. Repeating the threshold regression on just the same four sizes gives $\alpha_-=1.349\pm0.063$, close to the 21-size result. These finite-size fits measure different quantities and do not establish distinct asymptotic exponents.

The default fit of $R_N(\mathcal B)=C b^2(N/10000)^{2\alpha_{\mathrm{3D}}}$ uses all 51 displayed responses, minimizing squared residuals on the original response scale with weights $1/\mathrm{SE}(R_N)^2$. The result is **$\alpha_{\mathrm{3D}}=1.28142\pm0.00835$**. The inverse weighted normal matrix is scaled by $\chi^2/49$. This model-based uncertainty omits correlations between fields sharing sources. The separate archived threshold fit regresses log bracket midpoint against log size at 21 radii with equal weights, giving $\alpha_-=1.34045\pm0.02296$.

The response inset shows $R_N(\mathcal B)$ against $x=(a^2\mathcal B/\Phi_0)^2 N^{2\alpha_{\mathrm{3D}}}$ with $a=10^{-6}\,\mathrm m$ and $\mathcal B=10^{-9}b\,\mathrm T$. This uses one common grid cell. The factor $2\pi$ enters only the physical phase. `x_refit` uses the full response estimate, `x_manuscript` uses 1.281 and `x_threshold` uses the archived sign exponent.

## Replay the original solver

The original run arrays, per-field checkpoints and construction and analysis routines are under `source/original/`. Use the entry points in `scripts/`. They start from the frozen parent and exact saved samples and check the replay against the archived fits. Earlier exploratory scripts have dependencies on the larger research workspace and are preserved for provenance. See [HANDOFF.md](HANDOFF.md) for omissions.

```sh
python 3D/scripts/simulate.py --N 9737 --B-nT 1 --m2-over-J 4 --raw --out one_pair_of_fields
python 3D/scripts/simulate.py --B-nT 0 --out zero_replay
python 3D/scripts/simulate.py --out full_replay
```

The first command computes both 0 and 1 nT and saves dense Green columns. Omitting selectors runs the entire respective grid. Each run writes `recomputed_by_mass.csv` and per-field NPZs. Runs covering every mass also write `recomputed_max_relative_shift.csv`. Add `--raw` to the full replay for all raw sampled correlators, allowing about 314 GB plus working space. In `h435_N<N>_B<field>_mu<mass>_G.npy`, rows follow `boundary_local` and columns follow `source_local` of the corresponding field NPZ. The saved array includes the self-entries excluded by the fit.
