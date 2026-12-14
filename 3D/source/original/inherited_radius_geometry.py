"""Induce smaller balls from the physical wire slots of the frozen R=5.39 layout."""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import compute_three_magnetic_figures as m
from scan_coulomb_radius import ROOT, load_radius
from strict_loop_radius_scan import digest


PARENT = ROOT / "strict_loop_first_radius_1nT" / "R_5.362825"
TARGET_FRACTION = 0.873


@lru_cache(maxsize=1)
def _parent_layout():
    with np.load(PARENT / "frozen_layout.npz") as saved:
        rows, cols = saved["rows"], saved["cols"]
        master_ids = saved["master_vertex_ids"]
        areas = saved["signed_area_grid"]
        layout_hash = str(saved["layout_sha256"])
    if digest(rows, cols, areas) != layout_hash:
        raise RuntimeError("Frozen wire layout hash mismatch")
    with np.load(PARENT / "geometry.npz") as geometry:
        coordinates = geometry["X"]
    adjacency = sp.load_npz(PARENT / "adjacency.npz").tocsr()
    adjacency.sort_indices()
    parent_cx, _, _, ids = load_radius(5.39)
    np.testing.assert_array_equal(ids, master_ids)
    np.testing.assert_array_equal(parent_cx["X"], coordinates)
    if (adjacency != parent_cx["A"]).nnz:
        raise RuntimeError("Saved endpoint graph mismatch")
    with np.load(PARENT / "coulomb_connection.npz") as saved:
        a_parent = saved["a_per_nT"]
        if str(saved["frozen_layout_sha256"]) != layout_hash:
            raise RuntimeError("Saved magnetic connection belongs to a different layout")
    slot = m.positions(parent_cx, rows, cols)
    edge_indices = sp.csr_matrix(
        (1 + np.arange(len(a_parent)), (parent_cx["edge_u"], parent_cx["edge_v"])),
        shape=adjacency.shape,
    )
    factor = 2 * np.pi * 1.e-21 / m.PHI0  # one nT, one-micron wire pitch
    raw = (factor * (slot[parent_cx["edge_u"]] - (len(rows) - 1)/2)
           * (slot[parent_cx["edge_v"]] - (len(cols) - 1)/2))
    return dict(master_ids=master_ids, coordinates=coordinates, adjacency=adjacency, slot=slot,
                num_rows=len(rows), num_cols=len(cols), edge_indices=edge_indices,
                raw=raw, a_parent=a_parent, layout_hash=layout_hash, factor=factor)


def _shell_probes(cx, select_positions=None):
    rho = cx["ball"].rho
    levels, counts = np.unique(np.round(rho, 7), return_counts=True)
    outer_counts = counts[::-1].cumsum()[::-1]
    cutoff_index = int(np.argmin(np.abs(outer_counts / len(rho) - TARGET_FRACTION)))
    if cutoff_index == 0:
        raise ValueError("There is no interior shell")
    cutoff = float(np.mean(levels[cutoff_index-1:cutoff_index+1]))
    ids = np.flatnonzero(rho >= cutoff)
    xyz = np.round(cx["X"][ids, 1:], 8)
    ids = ids[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))]
    shell_rho = rho[ids]
    directions = cx["X"][ids, 1:] / np.linalg.norm(cx["X"][ids, 1:], axis=1)[:, None]

    # Keep the established uniform-matched-2048 radial quotas and angular matching.
    radii, layer = np.unique(np.round(shell_rho, 7), return_inverse=True)
    reference = np.sort(np.random.default_rng(124).choice(len(ids), 64, replace=False))
    desired = np.bincount(layer[reference], minlength=len(radii)) * 8
    capacity = np.bincount(layer, minlength=len(radii)) // 4
    quota = np.minimum(desired, capacity)
    for k in np.flatnonzero(desired > quota):
        missing = int(desired[k] - quota[k])
        for nearest in np.argsort(np.abs(radii - radii[k]), kind="stable"):
            amount = min(missing, int(capacity[nearest] - quota[nearest]))
            quota[nearest] += amount
            missing -= amount
            if missing == 0:
                break
        if missing:
            raise ValueError("Insufficient radial capacity for matched source design")
    quota *= 2
    slots = np.sort(np.concatenate([np.flatnonzero(layer == k)[:q] for k, q in enumerate(quota)]))
    if select_positions is None:
        select_positions = m.uniform_source_positions
    srcpos = select_positions(directions, slots, shell_rho)
    if len(srcpos) != 1024 or len(np.unique(srcpos)) != 1024:
        raise RuntimeError("Expected 1024 distinct source positions")
    probes = dict(ids=ids, source_ids=ids[srcpos], source_positions=srcpos)
    return probes, dict(rho_outer=cutoff, boundary_inner_radius=cutoff,
                        boundary_shell_width=float(cx["ball"].radius - cutoff),
                        first_boundary_layer=float(levels[cutoff_index]),
                        last_interior_layer=float(levels[cutoff_index - 1]),
                        n_targets=len(ids), n_sources=len(srcpos),
                        boundary_fraction=len(ids)/len(rho),
                        requested_boundary_fraction=TARGET_FRACTION)


def prepare_geometry(radius):
    """Return (complex, Coulomb phases per nT, probe IDs, JSON metadata).

    Slot numbers and raw phases come from the endpoint array. Fixing the
    constant of the gauge shift at vertex zero specifies the additive reference.
    The induced graph has its own Coulomb projection and derived ground shifts.
    """
    if not 5.0 <= radius <= 5.39 + 1.e-12:
        raise ValueError("The inherited layout scan supports radii 5.00 through 5.39")
    parent = _parent_layout()
    cx, _, _, master_ids = load_radius(radius)
    lookup = np.full(int(parent["master_ids"].max())+1, -1, dtype=np.int64)
    lookup[parent["master_ids"]] = np.arange(len(parent["master_ids"]))
    vertex_ids = lookup[master_ids]
    if np.any(vertex_ids < 0):
        raise ValueError("Radius includes vertices outside the fixed layout")
    np.testing.assert_array_equal(cx["X"], parent["coordinates"][vertex_ids])
    if (cx["A"] != parent["adjacency"][vertex_ids][:, vertex_ids]).nnz:
        raise RuntimeError("The smaller graph must be the induced parent graph")
    u, v = cx["edge_u"], cx["edge_v"]
    edge_ids = np.asarray(parent["edge_indices"][vertex_ids[u], vertex_ids[v]]).ravel() - 1
    if np.any(edge_ids < 0):
        raise RuntimeError("Retained edge absent from parent array")
    raw = parent["raw"][edge_ids]
    inherited = parent["a_parent"][edge_ids]
    D = cx["D"]
    laplacian = (D.T @ D).tocsc()
    factorization = splu(laplacian[1:, 1:])
    rhs = np.asarray(D.T @ raw).ravel()
    shift = np.zeros(cx["n"])
    shift[1:] = factorization.solve(rhs[1:])
    shift[1:] += factorization.solve((rhs-laplacian@shift)[1:])
    a = raw - D @ shift
    slot = parent["slot"][vertex_ids]
    r0, r1, c0, c1 = cx["F"].T
    signed_area = (slot[r1]-slot[r0]) * (slot[c1]-slot[c0])
    expected_flux = parent["factor"] * signed_area
    stokes_error = float(np.max(np.abs(cx["C"] @ a - expected_flux)))
    gauge_error = float(np.max(np.abs(D.T @ a)))
    if max(stokes_error, gauge_error) >= 1.e-8:
        raise RuntimeError("Coulomb divergence or original-face flux check failed")
    parent_error = float(np.max(np.abs(inherited - a)))
    if len(vertex_ids) == len(parent["master_ids"]) and parent_error > 1.e-10:
        raise RuntimeError("Endpoint phases differ from the saved frozen-layout calculation")
    cx.update(physical_wire_slot=slot, parent_vertex_ids=vertex_ids, master_vertex_ids=master_ids,
              parent_edge_ids=edge_ids, raw_a_per_nT=raw, gauge_shift_per_nT=shift,
              inherited_parent_a_per_nT=inherited)
    probes, shell = _shell_probes(cx)
    max_phase = float(np.max(np.abs(a)))
    meta = dict(R=float(radius), n_vertices=cx["n"], n_edges=len(u), n_faces=len(r0),
                parent_layout_sha256=parent["layout_hash"], parent_row_slots=parent["num_rows"],
                parent_column_slots=parent["num_cols"], x0=(parent["num_cols"]-1)/2,
                y0=(parent["num_rows"]-1)/2, wire_spacing_m=1.e-6,
                slot_convention="Use original endpoint slot indices with vacant rows/columns.",
                phase_convention="Project retained raw links on the induced graph; ground phases follow this projection.",
                max_face_flux_error_per_nT=stokes_error, max_coulomb_divergence_per_nT=gauge_error,
                projected_vs_restricted_parent_difference=parent_error,
                max_bond_phase_per_nT=max_phase, positive_bond_limit_nT=float(np.pi/2/max_phase),
                source_selection="uniform-matched-2048, deterministic 1024 source subset",
                **shell)
    return cx, a, probes, meta
