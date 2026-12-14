# Magnetic-field scaling of the 3D boundary dimension

The main panel shows the largest absolute fractional shift of the fitted boundary dimension across 33 masses, \(\mu=m^2/J=0,0.125,\ldots,4\). Each curve ends at the largest certified field in its scan. The inset uses an exponent fitted independently to the first loss of boundary-pair positivity.

The 21 threshold brackets give \(\mathcal B_-=9.949\,{\rm nT}\,(N/10{,}000)^{-1.34045}\) with \(R^2=0.99446\) in log coordinates and a slope standard error of 0.02296. A separate fit to just the four plotted sizes gives 1.34887. Across their shared inset range \(0.00309\le x\le1.238\), the highest response at fixed \(x\) is 1.38–1.40 times the lowest. The maximizing sampled mass is \(\mu=4\) at all 51 nonzero size–field combinations.

## Devices, field and flux

All four devices inherit the optimized physical wire ordering of the frozen \(R=5.97\) layout. To make a smaller device, take the induced radial ball, close unused integer slots in each wire family while preserving their order, freeze the resulting positions at \(1\,\mu{\rm m}\) pitch, then apply the graph Coulomb projection. Each size uses one frozen layout and one phase vector throughout its field and mass sweep.

The connectivity is three-dimensional hyperbolic. The physical row and column wires form a planar array. The applied field is \(\boldsymbol{\mathcal B}=\mathcal B\,\hat z\), normal to that array. An oriented square face with row slots \(r_0,r_1\) and column slots \(c_0,c_1\) has signed projected area \((r_1-r_0)(c_1-c_0)\,\mu{\rm m}^2\). Its flux is its projected area times the field. We checked each oriented phase sum against \(2\pi\mathcal B A_f^\perp/\Phi_0\).

For the **inset**, the common characteristic area \(A_{\square}=1\,\mu{\rm m}^2\) is one physical wire-grid cell. A graph face can enclose many such cells. Its actual signed area enters the Hamiltonian. Using a single reference cell in the horizontal coordinate keeps the fitted device-size dependence in \(N^{2\alpha_{\rm 3D}}\). Replacing this area by a different common value multiplies every \(x\) by the same constant. A size-dependent face area would change the relative alignment of the curves.

## Correlator and Witten fit

The fixed-reference Gaussian expansion retains terms through quadratic order about zero phase. For each bond \(ij\), \(w_{ij}=\cos(\mathcal B a_{ij})\), where \(a_{ij}\) is the Coulomb phase per nT. In units of \(J\), the Hessian is the weighted graph Laplacian plus the diagonal \(12-\deg i+\mu\). The connected propagator is \(0.01\,K^{-1}\) in the numerical normalization. The linear term shifts the Gaussian mean.

At each radius, a cut through complete radial shells gives the boundary fraction nearest 0.873. The archived, angularly matched 1,024 boundary sources and all boundary targets are fixed across masses and fields. The window contains **all distinct source–target pairs**, with each ordered pair weighted equally. For vertex radial coordinates \(\rho_i\) and unit angular directions \(\hat n_i\), the distance is

\[
d_\partial(s,t)=\tfrac12 e^{(\rho_s+\rho_t)/2}\,|\hat n_s-\hat n_t|.
\]

Pooled least squares with a free intercept fits \(\log G_\partial=c-\Delta\log d_\partial^2\). Constant shifts in the regression coordinates used by the solver leave the slope unchanged. The zero-field symmetry reduction reproduces the design weights of all 1,024 sources.

For each \((N,\mathcal B,\mu)\), the relative shift uses the zero-field fit at the same size and mass. To get a paired error, delete the same source column at every mass and at both fields, refit, and recompute the ratio. For the envelope, reselect the maximizing mass within every deletion. Each reported error is one source-jackknife standard error. At zero field all 33 shifts tie exactly and the summary leaves the maximizing mass blank. The tables include zero field, which is omitted from logarithmic axes.

## Threshold, exponent and inset

The threshold pair set is the full boundary against itself at every field. It contains every pair used for the dimension fit. For each of 21 compact radii, an interval certificate checks positivity up to the lower field endpoint for all boundary pairs and the continuous interval \(0\le\mu\le4\). At the upper endpoint, a specific boundary pair has a strictly negative inverse entry at \(\mu=4\). The Hessian remains positive definite through the bracket. The direct checks on the sampled fits additionally require a strictly positive minimum correlator at every plotted point.

Use the midpoint of each positive/negative bracket and fit
\[
\log(\mathcal B_-/\mathrm{nT})=\log C-\alpha_{\rm 3D}\log(N/10{,}000)
\]
by unweighted least squares. The 21 sizes range from 7,577 to 55,697 vertices. The slope standard error describes residual scatter about this fit on one family of nested graphs. The JSON also gives the range allowed by the threshold brackets alone and the sensitivity to using only the four plotted sizes.

The inset uses \(x=(A_{\square}\mathcal B/\Phi_0)^2N^{2\alpha_{\rm 3D}}\), with \(\Phi_0=h/(2e)\), the area in square metres, and the field in tesla. To quantify the collapse, interpolate \(\log Y_N\) linearly in \(\log x\) on 101 equally log-spaced points in the common measured range of all four curves. The reported spread is the ratio of the largest to the smallest interpolated \(Y_N\) at the same \(x\).

## Files and reproduction

| File | Contents |
|---|---|
| per_mass.csv | One row per size, field and mass, with \(\Delta\), its source-jackknife error, its zero-field reference, the signed \(R_\Delta\), its paired error and the smallest sampled correlator. |
| field_summary.csv | One row per size and field, with \(Y_N\), its paired error, the maximizing mass, tie count and inset coordinate. |
| thresholds.csv, collapse_fit.json | All 21 verified brackets and negative witness IDs, exponent fits and collapse diagnostics. |
| geometry.csv, plaquettes.csv.gz | Per-device geometry, readout and area statistics, plus all oriented face areas in square micrometres with wire vertex IDs. |
| layouts_and_samples.npz | One set of arrays per size with ordered wires, slots, edges, Coulomb phases (rad/nT), hyperboloid coordinates, and the exact source and target lists. Indices are local unless marked master_ids. |
| fits/ | Each file contains 33 full-data dimensions and the corresponding 33 by 1,024 matrix of leave-one-source-out estimates, ordered as in the saved source list. These arrays reproduce both the paired errors and the maximization within each replicate. |
| plot.py | Standalone figure reproduction from the CSV tables using NumPy, pandas, SciPy and Matplotlib. |
| geometry_record.py, scan.py | Certificate and area checks, fixed-reference fits and paired-jackknife extraction using the parent 3D project. |

To regenerate the figure from the downloaded tables, run **python3 plot.py** with the tables alongside the script. In the original project, reproduce the numerical run from the repository root with

~~~sh
export PYTHONPATH=.python-deps:.:scalable_layout
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=.mpl-cache
python3 r597_witten_scan/field_collapse_3d/geometry_record.py
python3 r597_witten_scan/field_collapse_3d/scan.py
python3 r597_witten_scan/field_collapse_3d/plot.py
~~~
