# Packed hyperbolic standalone package (2D)

This is the 2D Python package used to build the packed \{4,5\} layouts and reproduce the accompanying fit and threshold tables. Its reference graph, sparse largest-layout wire-junction matrix, certificates, and analysis tables are under `packed_hyperbolic/data/`.

The dense wire-layout archive is intentionally omitted. The sparse CSR layout is included. For the distinct square vertex-adjacency matrices and their naming/index conventions, see [`../../README.md`](../../README.md).

Run commands from this directory:

```sh
python3 -m pip install -r requirements.txt
python3 -m packed_hyperbolic plots --output figures
python3 -m packed_hyperbolic verify
```

The magnetic-response figure now uses all four documented sizes and includes
the fitted collapse inset. The zero-field figure still compares the two
endpoint sizes. See the [2D reproduction instructions](../../README.md#reproducing-the-four-size-magnetic-response-figure)
for the provenance of the intermediate tables and the fitted exponent.

To rebuild the exported adjacency matrices for all documented cutoffs, run
`python3 2D/scripts/build_matrices.py` from the repository root.
