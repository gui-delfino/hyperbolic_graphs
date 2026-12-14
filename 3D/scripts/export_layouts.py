"""Rebuild the 21 compact {4,3,5} arrays from the frozen parent."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.constants import e, h
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "source" / "original"
SCAN = ORIGINAL / "r597_witten_scan"
RUN = SCAN / "field_collapse_3d"
PARENT = ORIGINAL / "r520_followup" / "targeted" / "wire_s32943_e6_trim5.97.npz"
PARENT_SHA256 = "0b57bf9a1620ef56b53a50188208ec378db334586e13748372172da37de0e66b"
MASTER = ORIGINAL / "correlator_radius_search" / "geometry_R6p22.npz"

sys.path.insert(0, str(ORIGINAL))
from correlator_radius_search.project import project


THRESHOLDS = ROOT / "data" / "thresholds.csv"
SHELLS = SCAN / "shells.csv"


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def verify_parent():
    if hashlib.sha256(PARENT.read_bytes()).hexdigest() != PARENT_SHA256:
        raise ValueError("Expected the frozen R=5.97 parent snapshot.")


def induced_ball(master, radius):
    keep = master["X"][:, 0] <= np.cosh(radius) * (1 + 1e-12)
    ids = np.flatnonzero(keep)
    local = np.full(len(keep), -1, dtype=np.int64)
    local[ids] = np.arange(len(ids))
    u, v = master["edge_u"], master["edge_v"]
    edges = keep[u] & keep[v]
    f = master["F"]
    faces = local[f[keep[f].all(axis=1)]]
    return ids, local[u[edges]], local[v[edges]], faces


def compact_wires(parent, ids, parity):
    """Rank the inherited physical positions separately in each wire family."""
    selection = np.searchsorted(parent["master_ids"], ids)
    np.testing.assert_array_equal(parent["master_ids"][selection], ids)
    inherited = parent["slots"][selection]
    slots = np.empty_like(inherited)
    maps = []
    for family in (0, 1):
        wires = np.flatnonzero(parity == family)
        ordered = wires[np.argsort(inherited[wires])]
        assert np.all(np.diff(inherited[ordered]) > 0)
        slots[ordered] = np.arange(len(ordered))
        maps.append(ordered)
    return slots, maps[0], maps[1]


def boundary_cut(rho):
    levels, counts = np.unique(np.round(rho, 7), return_counts=True)
    population = counts[::-1].cumsum()[::-1]
    start = np.argmin(np.abs(population / len(rho) - 0.873))
    assert start > 0
    return float(np.mean(levels[start-1:start+1]))


def junction_limits(slots, u, v):
    first = np.full(len(slots), int(slots.max()) + 1, dtype=np.int64)
    last = np.full(len(slots), -1, dtype=np.int64)
    for wire, neighbor in ((u, v), (v, u)):
        np.minimum.at(first, wire, slots[neighbor])
        np.maximum.at(last, wire, slots[neighbor])
    assert np.all(last >= first)
    return first, last


def export_case(meta, master, parent, samples):
    n = int(meta["N"])
    radius = float(meta["R"])
    pitch = float(meta["pitch_um"])
    layout_id = f"h435_N{n}"
    graph_id = f"h435_R{radius:.2f}".replace(".", "p")
    run = {k[len(f"N{n}_"):]: samples[k] for k in samples.files if k.startswith(f"N{n}_")}
    saved_scan = bool(run)
    ids, u, v, faces = induced_ball(master, radius)
    xyz = master["X"][ids]
    rho = np.arccosh(np.maximum(xyz[:, 0], 1))
    parity = master["parity"][ids]
    rho_minus = boundary_cut(rho)
    if saved_scan:
        boundary, sources = run["boundary_local"], run["source_local"]
    else:
        boundary = np.flatnonzero(rho >= rho_minus)
        sources = np.empty(0, dtype=np.int64)
    assert len(ids) == n and len(u) == int(meta["edges"])
    assert np.all(parity[u] == 0) and np.all(parity[v] == 1)
    assert np.isclose(rho_minus, float(meta["rho_outer"]), rtol=0, atol=1e-12)
    assert len(boundary) == int(meta["boundary_vertices"])
    assert len(np.unique(sources)) == len(sources)
    assert np.isin(sources, boundary).all()
    np.testing.assert_array_equal(np.flatnonzero(rho >= rho_minus), np.sort(boundary))
    if saved_scan:
        for key, array in (("master_ids", ids), ("X", xyz), ("parity", parity),
                           ("edge_u", u), ("edge_v", v)):
            np.testing.assert_array_equal(array, run[key])
        assert len(sources) == int(meta["sources"])
        for key, array in (("target_sha256", boundary), ("source_sha256", sources)):
            assert digest(array) == meta[key]

    # Keep the simulation's original edge order in a separate array. CSR sorting
    # can change the order in storage, particularly in the physical junction grid.
    half = sparse.csr_matrix((np.ones(len(u), np.uint8), (u, v)), shape=(n, n))
    adjacency = (half + half.T).tocsr()
    slots, rows, cols = compact_wires(parent, ids, parity)
    if saved_scan:
        np.testing.assert_array_equal(slots*pitch, run["slots_um"])
        assert digest(slots) == meta["packed_slots_sha256"]
    if n == 9737:
        packed = SCAN / "packed_9737_comparison" / "packed_R5p10_layout.npz"
        with np.load(packed) as previous:
            np.testing.assert_array_equal(ids, previous["master_ids"])
            np.testing.assert_array_equal(slots, previous["slots"])
    if radius == float(parent["endpoint"]):
        np.testing.assert_array_equal(ids, parent["master_ids"])
        np.testing.assert_array_equal(slots, parent["slots"])
    # Recompute the Coulomb projection on each ball after closing gaps, then
    # retain the original saved values for exact solver replay across platforms.
    cx = dict(edge_u=u, edge_v=v, n=n, A=adjacency, deg=np.diff(adjacency.indptr))
    recomputed, err = project(cx, slots)
    phase = recomputed
    if saved_scan:
        phase = run["phase_per_nT"]
        np.testing.assert_allclose(recomputed, phase, atol=max(1e-11, err), rtol=0)
    assert len(phase) == len(u)
    junctions = sparse.csr_matrix((np.ones(len(u), np.uint8), (slots[u], slots[v])),
                                  shape=(len(rows), len(cols)))
    assert adjacency.nnz == 2 * len(u) and junctions.nnz == len(u)
    active_rows, active_cols = rows >= 0, cols >= 0
    occupied = junctions[active_rows][:, active_cols]
    assert (adjacency[rows[active_rows]][:, cols[active_cols]] != occupied).nnz == 0
    first, last = junction_limits(slots, u, v)
    r0, r1, c0, c1 = slots[faces].T
    areas = (r1 - r0) * (c1 - c0) * pitch**2
    if saved_scan:
        assert len(faces) == int(meta["graph_plaquettes"])
        assert np.max(np.abs(areas)) == float(meta["abs_area_max_um2"])
    # The saved directed edge phases must yield the flux of each physical loop.
    oriented = sparse.csr_matrix((phase, (u, v)), shape=(n, n))
    i, j, k, ell = faces.T
    loop = oriented[i, k].A1 - oriented[i, ell].A1 + oriented[j, ell].A1 - oriented[j, k].A1
    np.testing.assert_allclose(loop, 2*np.pi*areas*1e-21/(h/(2*e)), atol=1e-11, rtol=0)

    a_path = f"matrices/A_vertex_{layout_id}.npz"
    j_path = f"matrices/J_wire_{layout_id}.npz"
    vertex_path = f"layouts/vertices_{layout_id}.npz"
    wire_path = f"layouts/wire_order_{layout_id}.npz"
    sparse.save_npz(ROOT / a_path, adjacency)
    sparse.save_npz(ROOT / j_path, junctions)
    np.savez_compressed(ROOT / vertex_path, vertex_id=np.arange(n), master_ids=ids,
                        solver_id=np.arange(n), solver_to_vertex=np.arange(n), solver_master_ids=ids,
                        X=xyz, rho=rho, boundary_ids=boundary, source_ids=sources)
    np.savez_compressed(ROOT / wire_path, parity=parity, slots=slots, position_um=slots*pitch,
                        row_slot_to_vertex=rows, col_slot_to_vertex=cols, edge_u=u, edge_v=v,
                        phase_per_nT=phase, plaquettes=faces, signed_area_um2=areas,
                        first_junction_um=first*pitch, last_junction_um=last*pitch)
    zero_figure = n in (9737, 55697)
    return dict(
        graph_id=graph_id, layout_id=layout_id, N=n, edge_count=len(u),
        rho_cut=radius, rho_minus=rho_minus, rho_max=float(rho.max()),
        first_boundary_shell=float(rho[boundary].min()), boundary_count=len(boundary),
        n_sources=len(sources), n_rows=len(rows), n_cols=len(cols), n_plaquettes=len(faces),
        pitch_um=pitch, longest_wire_um=float(np.max(last-first))*pitch,
        largest_plaquette_um2=float(np.max(abs(areas))),
        largest_plaquette_mm2=float(np.max(abs(areas)))/1e6,
        field_direction=meta["field_direction"], source_sha256=digest(sources) if saved_scan else "",
        boundary_sha256=digest(boundary), slots_sha256=digest(slots),
        included_zero_field_figure=zero_figure, included_magnetic_figure=saved_scan,
        source_run=(RUN / "scan.py" if saved_scan else SCAN / "packed_radius_thresholds/thresholds.py").relative_to(ROOT).as_posix(),
        zero_field_run=(f"source/original/r597_witten_scan/field_collapse_3d/fits/R{radius:.2f}_B0.00000.npz"
                        if saved_scan else ""),
        source_configuration="source/run_config.json" if saved_scan else "data/thresholds.csv",
        parent_layout=PARENT.relative_to(ROOT).as_posix(),
        parent_layout_id="h435_N55697", parent_radius=float(parent["endpoint"]),
        parent_sha256=PARENT_SHA256,
        slot_policy="parent" if n == 55697 else "stable_rank_per_family",
        phase_origin="saved and independently recomputed" if saved_scan else "projected after compacting the frozen parent",
        max_abs_phase_rad_per_nT=float(np.max(abs(phase))),
        adjacency=a_path, junctions=j_path, vertices=vertex_path, wire_order=wire_path,
    )


def main():
    verify_parent()
    for directory in ("layouts", "matrices", "metadata"):
        (ROOT / directory).mkdir(exist_ok=True)
    with np.load(MASTER) as archive:
        master = {k: archive[k] for k in archive.files}
    with (RUN / "geometry.csv").open(newline="") as stream, np.load(PARENT) as parent, \
            np.load(RUN / "layouts_and_samples.npz") as samples:
        figure_configs = {float(meta["R"]): meta for meta in csv.DictReader(stream)}
        with SHELLS.open(newline="") as shell_stream, THRESHOLDS.open(newline="") as thresholds:
            shells = {float(row["R"]): row for row in csv.DictReader(shell_stream)}
            records = []
            for row in csv.DictReader(thresholds):
                radius = float(row["R"])
                shell = shells[radius]
                assert int(row["N"]) == int(shell["n_vertices"])
                assert int(row["boundary_vertices"]) == int(shell["n_targets"])
                meta = figure_configs.get(radius, dict(
                    R=radius, N=row["N"], pitch_um=1,
                    edges=shell["n_edges"], boundary_vertices=shell["n_targets"],
                    rho_outer=shell["rho_cut"],
                    field_direction="+z (normal to planar physical wires)",
                ))
                records.append(export_case(meta, master, parent, samples))
    assert len({r["N"] for r in records}) == len(records) == 21
    largest = max(records, key=lambda rec: rec["N"])
    data = {
        "layouts": records,
        "conventions": {
            "paths": "Relative to 3D/.",
            "indexing": "Zero-based local IDs. solver_id and solver_to_vertex are identity maps. master_ids maps into the R=6.22 geometry cache, which has no wire slots. solver_master_ids is the same geometry map.",
            "X": "Hyperboloid (X0, X1, X2, X3), X0^2 - |Xspatial|^2 = 1. Radii are in curvature units.",
            "rho_cut": "Nominal graph radius R. The outermost retained vertex is at rho_max.",
            "rho_minus": "Midpoint cut for the target shell population nearest 87.3%. Named rho_outer in the original geometry.csv.",
            "boundary_ids": "Boundary vertices with rho >= rho_minus. For figure scans, target and source arrays preserve the saved run order. The other 17 exports list boundary vertices in local-ID order and have empty source arrays.",
            "adjacency": "Symmetric uint8 CSR. Each undirected honeycomb edge appears twice, so edge_count = nnz / 2.",
            "junctions": "uint8 CSR indexed by row slot and column slot. A 1 is an intended junction. Each edge appears once.",
            "packing": "All devices use the R=5.97 parent. Restrict the graph and rank surviving slots within each family, then freeze and project to Coulomb gauge. The ordering is preserved.",
            "grid_shape": "n_rows and n_cols count occupied slots. Every slot is occupied.",
            "wires": "parity 0 = row, 1 = column. slots are physical indices within each family. Multiply by pitch_um to obtain position_um.",
            "length": "Last minus first intended junction coordinate in micrometers along a wire, without leads or padding.",
            "area": "Signed area in square micrometers = (row1 - row0) * (col1 - col0) in physical coordinates. The reported maximum uses the absolute value.",
            "plaquettes": "Local wire vertex IDs per face in order row0, row1, col0, col1.",
            "phase_per_nT": "Coulomb phase in rad/nT in the order edge_u (row) to edge_v (column). Coupling at field B_nT is cos(B_nT * phase_per_nT). At zero field every weight is 1.",
            "hashes": "SHA-256 of contiguous little-endian int64 vectors in listed order.",
        },
        "manuscript_check": {
            "layout_id": largest["layout_id"],
            "manuscript": dict(rho_cut=5.97, rho_minus=4.92, longest_wire_um=27000, largest_plaquette_mm2=1.053),
            "run": {k: largest[k] for k in ("rho_cut", "rho_minus", "longest_wire_um", "largest_plaquette_mm2")},
            "matches_at_printed_precision": dict(
                rho_cut=round(largest["rho_cut"], 2) == 5.97,
                rho_minus=round(largest["rho_minus"], 2) == 4.92,
                longest_wire_um=round(largest["longest_wire_um"], -3) == 27000,
                largest_plaquette_mm2=round(largest["largest_plaquette_mm2"], 3) == 1.053,
            ),
            "wire_difference_um": largest["longest_wire_um"] - 27000,
            "note": "The longest span is 27,898 micrometers, which rounds to 2.8e4 micrometers at two significant figures.",
        },
    }
    metadata = ROOT / "metadata"
    (metadata / "layouts.json").write_text(json.dumps(data, indent=2) + "\n")
    with (metadata / "layout_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for row in records:
        print(row["layout_id"], row["edge_count"], "edges,", row["boundary_count"], "boundary sites")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
