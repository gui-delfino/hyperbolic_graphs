#!/usr/bin/env python3
"""Build the 2D vertex-adjacency and wire-junction CSR matrices."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "2D" / "source" / "packed_hyperbolic_standalone"
DEST = ROOT / "2D"
sys.path.insert(0, str(SOURCE))

from packed_hyperbolic.layout import compactify  # noqa: E402


# Exact prefix layouts used for the 2D intermediate-size scaling plots.
# The 10.2271165567 cutoff is kept just below the next-shell threshold so
# compactify returns N=54,986 (rho_max is reported separately in metadata).
EXTRA_LAYOUTS = [
    (10.1225683663, 50046),
    (10.2271165567, 54986),
    (10.8172677369, 99981),
]


def radius_tag(radius):
    return f"{radius:.10f}".rstrip("0").rstrip(".").replace(".", "p")


def write_rows(path, rows):
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    data_dir = SOURCE / "packed_hyperbolic" / "data"
    with (data_dir / "thresholds.csv").open(newline="") as stream:
        reference = list(csv.DictReader(stream))
    layouts = {(float(row["radius"]), int(row["vertices"])) for row in reference}
    layouts.update(EXTRA_LAYOUTS)
    layouts = sorted(layouts, key=lambda item: (item[1], item[0]))

    matrix_dir = DEST / "matrices"
    order_dir = DEST / "layouts"
    metadata_dir = DEST / "metadata"
    for directory in (matrix_dir, order_dir, metadata_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest = []
    for radius, expected_n in layouts:
        layout = compactify(radius)
        if layout.vertices != expected_n:
            raise RuntimeError(
                f"R={radius:.12g} gave N={layout.vertices}; expected N={expected_n}"
            )

        u, v = layout.edges.T
        n = layout.vertices
        rows = np.concatenate((u, v))
        cols = np.concatenate((v, u))
        A = csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n))
        A.sum_duplicates()
        A.data[:] = 1
        A.eliminate_zeros()
        if A.nnz != 2 * len(layout.edges) or np.any(A.diagonal()):
            raise RuntimeError(f"Vertex adjacency check failed for N={n}")

        J = layout.matrix().tocsr()
        if J.nnz != len(layout.edges):
            raise RuntimeError(f"Wire-junction matrix check failed for N={n}")
        stored_csr_match = None
        if n == 140011:
            original = load_npz(data_dir / "R11p1546_matrix_csr.npz")
            stored_csr_match = bool(original.shape == J.shape and (original != J).nnz == 0)
            if not stored_csr_match:
                raise RuntimeError("Generated N=140,011 wire matrix differs from bundled CSR")

        tag = radius_tag(radius)
        a_name = f"A_vertex_N{n}_R{tag}.npz"
        j_name = f"J_wire_N{n}_R{tag}.npz"
        o_name = f"wire_order_N{n}_R{tag}.npz"
        save_npz(matrix_dir / a_name, A, compressed=True)
        save_npz(matrix_dir / j_name, J, compressed=True)

        row_ids = layout.wire_ids(0)
        column_ids = layout.wire_ids(1)
        np.savez_compressed(order_dir / o_name,
            row_vertex_ids=row_ids.astype(np.int32, copy=False),
            column_vertex_ids=column_ids.astype(np.int32, copy=False),
            row_slot_um=layout.slot_um[row_ids].astype(np.int32, copy=False),
            column_slot_um=layout.slot_um[column_ids].astype(np.int32, copy=False))

        boundary = layout.boundary()
        rho_values = layout.rho
        n_h = int(np.count_nonzero(layout.family == 0))
        n_v = int(np.count_nonzero(layout.family == 1))
        record = {
            "vertices": n,
            "rho_cut": radius,
            "rho_max": float(rho_values.max()),
            "rho_minus": float(rho_values[boundary[0]]),
            "boundary_vertices": int(len(boundary)),
            "pitch_um": 1,
            "horizontal_wires": n_h,
            "vertical_wires": n_v,
            "undirected_edges": int(len(layout.edges)),
            "vertex_adjacency_nnz": int(A.nnz),
            "vertex_adjacency_file": f"matrices/{a_name}",
            "wire_junction_shape": [n_h, n_v],
            "wire_junction_nnz": int(J.nnz),
            "wire_junction_file": f"matrices/{j_name}",
            "wire_order_file": f"layouts/{o_name}",
            "matches_bundled_N140011_wire_csr": stored_csr_match,
            "longest_wire_um": int(layout.longest_wire_um()),
            "node_order": "canonical reference-graph order; retained IDs are a prefix",
            "boundary_rule": "complete outer shells chosen for population nearest to 61.8%",
        }
        manifest.append(record)
        print(f"Wrote N={n:,}, R={radius:g}: A {A.shape}/{A.nnz:,} nnz; J {J.shape}/{J.nnz:,} nnz")

    (metadata_dir / "layouts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_rows(metadata_dir / "layout_manifest.csv", manifest)


if __name__ == "__main__":
    main()
