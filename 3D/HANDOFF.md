# 3D handoff

Extract `hyperbolic_graphs_3D.zip` into the repository root. The [README](README.md) covers installation, array formats and solver replay.

## What is shared

Every device comes from `wire_s32943_e6_trim5.97.npz`. Filtering each parent's two ordered lists reproduces every exported slot after closing gaps. All 55 field checkpoints have matching wire, source and target hashes for their device. At 9,737 and 55,697 vertices the two figures share the identical zero-field rows, including errors.

The earlier 9,737-site plotting table reused zero-field calculations on the **same $R=5.10$ graph**. The cache traced 32 masses to a scan labeled 5.50 and the $\mu=2.25$ check to a scan labeled 6.06. Those runs used different physical slots with the same vertex order and readout. At zero field every bond has unit weight. The exported figure uses the direct 5.97-parent scan for all 33 masses at each size. The [comparison table](data/zero_field_archive_check.csv) preserves the earlier numbers. The largest changes at 9,737 sites are $2.38\times10^{-13}$ or less in $\Delta$ and $2.60\times10^{-13}$ or less in its standard error.

## Checks

The following commands were run from a clean extraction. Tests used Python 3.9 with the pinned libraries available locally and a noninteractive plotting backend.

```sh
python -m pip check
python 3D/scripts/validate.py --recertify
python 3D/scripts/reproduce.py --also-threshold --out reproduced
python 3D/scripts/export_layouts.py
python 3D/scripts/export_tables.py
python 3D/scripts/fit_collapse.py
python 3D/scripts/validate.py
python 3D/scripts/reproduce.py --also-threshold
python 3D/scripts/simulate.py --N 9737 --B-nT 1 --m2-over-J 4 --raw --out one_pair_of_fields
```

The checks cover all four graph and wire matrices, mappings, projected loop fluxes, boundary and source IDs, all 1,815 saved fits, paired errors, the response and threshold fits, 21 sign brackets and 34 zero-field and 51 magnetic markers with error bars. A separate `python 3D/scripts/simulate.py --B-nT 1 --out direct_one` replay reproduced the per-mass table and source-deletion estimates exactly for all 264 measurements at 0 and 1 nT. Direct replays at the last plotted field and $\mu=4$ also matched all four endpoints.

## Outputs and manuscript differences

All regenerated figures label size as $N$. Original PDFs inside `source/original/` retain their historical notation.

- `figures/witten_3d_no_field.pdf` shows the continuum and leading lattice correction. The earlier `witten_zero_field.pdf` also shows the isotropic fourth-order spatial reference. Use `--include-h4` to display it.
- `figures/max_abs_Rdelta_vs_B_with_collapse_inset_3D_updated.pdf` uses the 51-point response refit, $\alpha_{\mathrm{3D}}=1.281424\pm0.008350$. This agrees at printed precision with $1.281\pm0.008$. The older `max_abs_Rdelta_vs_B_with_collapse_inset_3D.pdf` used the 21-size sign-threshold slope $1.340447\pm0.022961$. Use `--inset threshold` for that choice.
- `figures/max_abs_Rdelta_vs_B_3D_threshold.pdf` shows the same magnetic data with the earlier threshold scaling. The insets label the response exponent $\alpha_{\mathrm{3D}}$ and the sign-change exponent $\alpha_-$. Even on the same four devices the threshold fit gives $1.349\pm0.063$. See the [endpoint comparison](README.md#field-endpoints-and-collapse).
- At 55,697 sites, $R=5.97$, $\rho_-=4.9176657$ and the maximum area of 1.052590 mm² agree with the manuscript after rounding. The longest first-to-last junction span is **27,898 µm**, 898 µm above 27,000 µm. At two significant figures it is $2.8\times10^4$ µm.

## Provenance and limits

The numerical runs are included under `source/original/r597_witten_scan/field_collapse_3d/`. The comparison data are in `packed_9737_comparison/`. The original manuscript PDFs under the two requested final names, the vector digitization code and its recovered points and covariance were unavailable. The included PDFs are regenerations. The masks follow the earlier archived figures. Final typesetting and any later changes to the masks could not be checked against the manuscript originals. The response estimator is a reconstruction from the numerical tables.

No separate raw Green-column archive was located. The [solver commands](README.md#replay-the-original-solver) regenerate those arrays. All four figure devices can be replayed offline with the supplied inputs. The upstream optimizer's preliminary wire snapshots, previous parent layouts and a standalone example's hard-coded wire lists in the packaged copy of `compute_three_magnetic_figures.py` are intentionally omitted. Its numerical solver routines are unchanged. Historical search scripts and original project paths document provenance. The supported reproduction starts from the frozen parent, so the upstream search and old readout caches are unnecessary.
