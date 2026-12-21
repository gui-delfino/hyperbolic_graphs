"""Replay the archived positivity brackets against freshly projected phases."""

import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import csv
import json
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import _intervals as check
from ._numerics import coulomb_phases
from .layout import DATA, REFERENCE_RADIUS, compactify, crossings


def verify_matrix(full_dense=False):
    layout = compactify(REFERENCE_RADIUS)
    expected = layout.matrix()
    matrix = sparse.load_npz(DATA/"R11p8584_matrix_csr.npz")
    if matrix.shape != (141151,140980) or matrix.nnz != 440600 or (matrix!=expected).nnz:
        raise ArithmeticError("CSR matrix disagrees with the packed graph")
    if crossings(layout.slot_um[layout.edges]) != matrix.nnz or layout.longest_wire_um() != 64383:
        raise ArithmeticError("The physical wire order fails the span or intersection check")
    dense_path = DATA/"R11p8584_matrix_dense.npz"
    if dense_path.exists():
        with ZipFile(dense_path) as archive, archive.open("layout.npy") as member:
            if np.lib.format.read_magic(member)!=(2,0):
                raise ValueError("Unexpected NumPy file format for the dense matrix")
            if np.lib.format.read_array_header_2_0(member)!=(expected.shape,False,np.dtype("uint8")):
                raise ValueError("Dense matrix header does not match the CSR file")
            if full_dense:
                for start in range(0,matrix.shape[0],96):
                    stop = min(start+96,matrix.shape[0])
                    data = member.read((stop-start)*matrix.shape[1])
                    actual = np.frombuffer(data,dtype=np.uint8).reshape(stop-start,matrix.shape[1])
                    if not np.array_equal(actual,matrix[start:stop].toarray()):
                        raise ArithmeticError(f"Dense matrix does not match CSR beginning at row {start}")
                if member.read(1):
                    raise ValueError("Extra bytes after dense matrix")
    elif full_dense:
        raise FileNotFoundError("The dense archive is not packaged; the sparse CSR check has already passed.")
    print(f"Matrix verified: {matrix.shape[0]:,} × {matrix.shape[1]:,}, {matrix.nnz:,} junctions",flush=True)


def _check_coverage(boxes, start, stop):
    """Check every elementary field interval for coverage of all masses."""
    levels = sorted({field for box in boxes for field in box[:2]})
    if not levels or (levels[0], levels[-1]) != (start, stop) or start >= stop:
        raise ArithmeticError("Certificate does not cover the requested field interval")
    for bl, bh, ml, mh in boxes:
        if not (bl < bh and 0. <= ml < mh <= 4.):
            raise ArithmeticError("Invalid field or mass interval")
    for lo, hi in zip(levels, levels[1:]):
        spans = sorted((a,b) for low,high,a,b in boxes if low <= lo and hi <= high)
        if not spans or spans[0][0] != 0. or spans[-1][1] != 4. or any(
            u[1] != v[0] for u,v in zip(spans, spans[1:])
        ):
            raise ArithmeticError("Certificate misses part of the mass interval")


def _check_boxes(edges, phase, err, pin, boundary_mask, start, stop, proof):
    if start * (abs(phase).max() + err) >= np.pi / 2 - 1e-14:
        raise ArithmeticError("The first interval exceeds the positive-bond range")
    _, _, gap = check.global_comparison(edges, phase, err, pin, 0., stop, start=start)
    if not gap > 0:
        raise ArithmeticError("The comparison matrix failed the stability check")
    graph = check.adjacency(len(pin), *edges.T, np.ones(len(edges), np.int8))
    patches = check.patches(edges, phase, err, pin, 0., boundary_mask, graph,
                            stop, proof["patch_depth"], start=start)
    boxes = proof["boxes_per_patch"]
    if not patches or [p.size for p in patches] != proof["patch_sizes"] or len(patches) != len(boxes):
        raise ArithmeticError("The reconstructed patches disagree with the archived proof")
    for patch, rectangles in zip(patches, boxes):
        _check_coverage(rectangles, start, stop)
        for lo, hi, ml, mh in rectangles:
            if not patch.check(err, lo, hi, (ml+mh)/2., (mh-ml)/2.):
                raise ArithmeticError("Local inverse positivity check failed")


def _witness(edges, phase, err, pin, field, source, target):
    """Enclose the negative entry using a comparison solve and a residual check."""
    u, v = edges.T
    n = len(pin)
    nominal = np.cos(field * phase)
    lo, hi = check.weights(phase, err, field, field)
    width = np.maximum(nominal - lo, hi - nominal) + 1e-14
    E = sparse.diags(check.rowsum(n,u,v,width) + 1e-13) + check.adjacency(n,u,v,width)
    K = check.precision(edges, nominal, pin, 4.)
    M = (sparse.diags(pin + 4. + check.rowsum(n,u,v,lo) - 1e-12)
         - check.adjacency(n,u,v,np.maximum(abs(lo),abs(hi))))
    rhs = np.zeros(n)
    rhs[source] = 1.
    x = splu(K, permc_spec="MMD_AT_PLUS_A").solve(rhs)
    residual = (abs(rhs - K@x) + E@abs(x)
                + check.ROUND * (rhs + abs(K)@abs(x) + E@abs(x)))
    residual = residual * (1 + check.ROUND) + 1e-300
    del K, E, width, nominal, lo, hi
    solve = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A")
    h = solve.solve(np.ones(n))
    margin = check.h_margin(M, h)
    if not (h.min() > 0 and margin.min() > 0):
        raise ArithmeticError("Invalid comparison vector")
    z = solve.solve(residual)
    rem = abs(residual - M@z) + check.ROUND * (abs(M)@abs(z) + residual)
    error = (abs(z[target]) + h[target] * max(rem/margin)) * (1 + 1e-12) + 1e-300
    if not x[target] + error < 0:
        raise ArithmeticError("The negative witness did not survive the error bound")
    return float(x[target]), float(error)


def verify_thresholds(selected=()):
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled to replay the certificates")
    with (DATA/"thresholds.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    records = json.loads((DATA/"threshold_details.json").read_text())
    if len(rows) != 22 or {row["radius"] for row in rows} != set(records):
        raise ValueError("Expected the 22 bundled GIG threshold records")
    requested = set(selected)
    missing = requested - {float(k) for k in records}
    if missing:
        raise ValueError(f"No bundled threshold for {sorted(missing)}")
    for row in rows:
        radius = float(row["radius"])
        if requested and radius not in requested:
            continue
        layout = compactify(radius)
        n, edges = layout.vertices, layout.edges
        bd = layout.boundary()
        record = records[row["radius"]]
        device = record["device_and_positivity_check"]
        if not (n == int(row["vertices"]) == device["vertices"]
                and len(bd) == int(row["boundary_vertices"]) == device["boundary_vertices"]
                and layout.longest_wire_um() == int(row["longest_wire_um"]) < 64400
                and crossings(layout.slot_um[edges]) == len(edges)):
            raise ArithmeticError("Geometry differs from the threshold record")
        phase, stats = coulomb_phases(edges,layout.faces,layout.slot_um,layout.family==0,radius)
        err = stats["edge_phase_error_bound_rad"]
        pin = 5. - np.bincount(edges.ravel(), minlength=n)
        mask = np.zeros(n, bool)
        mask[bd] = True
        low = float(row["all_pairs_positive_through_nT"])
        high = float(row["negative_at_mass4_nT"])
        if radius == REFERENCE_RADIUS:
            proof = json.loads((DATA/"certificate_R11p8584.json").read_text())
            if proof["radius"] != radius:
                raise ArithmeticError("Wrong full-size certificate")
            mass = proof["mass_interval"]
            stop = proof["field_from_zero_through_nT"]
        else:
            proof = device["certificate"]
            mass = proof["mass_range"]
            stop = proof["certified_through_nT"]
        if mass != [0., 4.] or stop != low or not low < float(row["estimated_crossing_at_mass4_nT"]) < high:
            raise ArithmeticError("Inconsistent field or mass limits")
        _check_boxes(edges, phase, err, pin, mask, proof["positive_bonds_through_nT"], low, proof)
        source, target = int(row["source"]), int(row["target"])
        if source == target or not all(0 <= s < n and mask[s] for s in (source, target)):
            raise ArithmeticError("Invalid boundary pair")
        value, error = _witness(edges, phase, err, pin, high, source, target)
        wit = record["negative_witness"]
        expected = float(row["normalized_correlator"])
        bound = float(row["absolute_error_bound"])
        if not ((source, target, high, 4.) == (wit["source"], wit["target"], wit["field_nT"], wit["m2_over_J"])
                and (expected, bound) == (wit["normalized_correlator"], wit["absolute_error_bound"])
                and bound >= 0 and expected + bound < 0 and abs(expected - value) <= error + bound):
            raise ArithmeticError("The negative witness disagrees with the archived interval")
        print(f"R={radius:g}: all boundary pairs positive through {low:.12g} nT, "
              f"negative pair verified at {high:.12g} nT", flush=True)
