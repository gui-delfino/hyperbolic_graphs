"""Check the physical parent, sparse export, analysis tables and paired error estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.constants import h, e
from threadpoolctl import threadpool_limits

from fit_collapse import fit_response, fit_thresholds
from export_layouts import PARENT, PARENT_SHA256, induced_ball, verify_parent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ORIGINAL = ROOT / "source/original"
SCAN = ORIGINAL / "r597_witten_scan"
RUN = SCAN / "field_collapse_3d"
MASSES = np.arange(33) / 8
SIZES = [9737, 16517, 28937, 55697]
equal = np.testing.assert_array_equal


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def close(actual, expected, tol=2e-14):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def validate_layout(rec, parent, archive, master):
    n = rec["N"]
    assert rec["layout_id"] == f"h435_N{n}" and rec["parent_radius"] == 5.97
    assert ROOT / rec["parent_layout"] == PARENT and rec["parent_layout_id"] == "h435_N55697"
    assert rec["parent_sha256"] == PARENT_SHA256
    scanned = rec["included_magnetic_figure"]
    for key in ("source_run", "source_configuration"):
        assert (ROOT / rec[key]).is_file()
    if scanned:
        assert (ROOT / rec["zero_field_run"]).is_file()
    else:
        assert rec["zero_field_run"] == "" and rec["source_sha256"] == ""
    a = sparse.load_npz(ROOT / rec["adjacency"])
    j = sparse.load_npz(ROOT / rec["junctions"])
    for matrix in (a, j):
        assert matrix.format == "csr" and matrix.dtype == np.uint8
        assert matrix.has_canonical_format and np.all(matrix.data == 1)
    assert a.shape == (n, n) and (a != a.T).nnz == 0 and not a.diagonal().any()
    assert j.shape == (rec["n_rows"], rec["n_cols"])
    assert a.nnz == 2*j.nnz == 2*rec["edge_count"]
    with np.load(ROOT / rec["vertices"]) as vertices, np.load(ROOT / rec["wire_order"]) as wire:
        ids, rho = vertices["master_ids"], vertices["rho"]
        src, bd = vertices["source_ids"], vertices["boundary_ids"]
        equal(vertices["vertex_id"], np.arange(n))
        equal(vertices["solver_to_vertex"][vertices["solver_id"]], np.arange(n))
        equal(vertices["solver_master_ids"], ids)
        equal(ids, np.flatnonzero(master["X"][:, 0] <= np.cosh(rec["rho_cut"])*(1+1e-12)))
        equal(vertices["X"], master["X"][ids])
        close(rho, np.arccosh(np.maximum(vertices["X"][:,0],1.)))
        close(rho.max(), rec["rho_max"])
        equal(np.sort(bd), np.flatnonzero(rho >= rec["rho_minus"]))
        assert len(bd) == rec["boundary_count"] and np.isin(src, bd).all()
        assert len(np.unique(src)) == len(src) == rec["n_sources"] == (1024 if scanned else 0)
        slots = wire["slots"]
        if scanned:
            for key, values in (("master_ids",ids), ("X",vertices["X"]), ("source_local",src),
                                ("boundary_local",bd), ("slots_um",slots*rec["pitch_um"]), ("parity",wire["parity"]),
                                ("edge_u",wire["edge_u"]), ("edge_v",wire["edge_v"]),
                                ("phase_per_nT",wire["phase_per_nT"])):
                equal(values, archive[f"N{n}_{key}"])
            assert digest(src) == rec["source_sha256"]
        else:
            equal(bd, np.flatnonzero(rho >= rec["rho_minus"]))
        assert digest(slots) == rec["slots_sha256"]
        assert digest(bd) == rec["boundary_sha256"]
        # Independently filter the ordered parent list. No child may reorder wires.
        for family, key in enumerate(("row_slot_to_vertex","col_slot_to_vertex")):
            order = wire[key]
            equal(slots[order], np.arange(len(order)))
            equal(np.sort(order), np.flatnonzero(wire["parity"] == family))
            parent_family = np.flatnonzero(master["parity"][parent["master_ids"]] == family)
            sequence = parent["master_ids"][parent_family[np.argsort(parent["slots"][parent_family])]]
            equal(ids[order], sequence[np.isin(sequence, ids)])
        rows, cols = wire["row_slot_to_vertex"], wire["col_slot_to_vertex"]
        assert (a[rows][:, cols] != j).nnz == 0
        u, v = wire["edge_u"], wire["edge_v"]
        assert np.all(a[u, v].A1 == 1) and len(u) == j.nnz
        for lines, block in ((rows,j), (cols,j.T.tocsr())):
            assert np.all(np.diff(block.indptr)>0)
            close(wire["first_junction_um"][lines], block.indices[block.indptr[:-1]]*rec["pitch_um"])
            close(wire["last_junction_um"][lines], block.indices[block.indptr[1:]-1]*rec["pitch_um"])
        close(np.max(wire["last_junction_um"]-wire["first_junction_um"]), rec["longest_wire_um"])
        f = wire["plaquettes"]
        expected_ids, expected_u, expected_v, expected_faces = induced_ball(master, rec["rho_cut"])
        equal(ids, expected_ids)
        equal(wire["parity"], master["parity"][ids])
        equal(u, expected_u)
        equal(v, expected_v)
        equal(f, expected_faces)
        assert len(f) == rec["n_plaquettes"]
        r0, r1, c0, c1 = wire["position_um"][f].T
        area = (r0-r1)*(c0-c1)
        equal(area, wire["signed_area_um2"])
        close(abs(area).max(), rec["largest_plaquette_um2"])
        close(abs(area).max()/1e6, rec["largest_plaquette_mm2"])
        phase = sparse.csr_matrix((wire["phase_per_nT"],(u,v)), shape=a.shape)
        p, q, s, t = f.T
        flux = phase[p,s].A1 - phase[p,t].A1 + phase[q,t].A1 - phase[q,s].A1
        close(flux, 2*np.pi*area*1e-21/(h/(2*e)), 1e-11)
        close(np.asarray((phase-phase.T).sum(axis=1)), 0, 1e-9)
    print(f"{rec['layout_id']} verified against R=5.97, {j.nnz} junctions, {len(bd)} boundary sites")


def validate_zero(data):
    zero = read(DATA / "zero_field_scaling.csv")
    key = ["layout_id","N","B_nT","m2_over_J","delta","delta_se","jackknife_file"]
    expected = data[(data.B_nT == 0) & data.N.isin([9737,55697])]
    equal(zero.assign(B_nT=0.)[key].values, expected[key].values)
    assert len(zero) == 66 and zero.included_in_figure.sum() == 34
    old = read(SCAN / "packed_9737_comparison/witten_data.csv")
    equal(zero.included_in_figure, old.displayed)
    check = read(DATA/"zero_field_archive_check.csv")
    for k, old_k in [("delta", "Delta"), ("delta_se","Delta_jackknife_stderr")]:
        equal(zero[k],check[k])
        equal(check["archived_"+k],old[old_k])
        close(check[k+"_difference"], zero[k]-old[old_k])
        close(zero[k],old[old_k],1e-11)
    ref = read(DATA / "zero_field_reference_curves.csv")
    equal(ref.m2_over_J, np.linspace(0,4,501))
    h2 = 1/np.sqrt(5.)
    target = ref.m2_over_J/(8*h2)
    for order, key in enumerate(["continuum", "lattice_h2", "lattice_isotropic_h4"]):
        x = ref[key]*(ref[key]-2)
        f = x.copy()
        if order >= 1:
            f += h2*x*(x+2)/5
        if order == 2:
            f += h2*h2*(2*x**3+20*x*x+27*x)/105
        close(f, target)
    print("Zero field verified at 66 masses across both devices, including the 34 displayed markers.")


def se(replicates):
    return np.std(replicates, axis=-1)*np.sqrt(replicates.shape[-1]-1)


def validate_fits(data, summary, layouts, config):
    assert len(data)==1815 and len(summary)==55 and summary.included_in_figure.sum()==51
    assert not data.duplicated(["layout_id","B_nT","m2_over_J"]).any()
    assert data.in_maximum.all() and (data.min_sampled_G>0).all()
    equal(data.field_in_figure, data.B_nT>0)
    equal(summary.included_in_figure, summary.B_nT>0)
    equal(config["mass_grid_m2_over_J"], MASSES)
    for case in config["magnetic"]:
        layout = case["layout_id"]
        meta = layouts[layout]
        points = summary[summary.layout_id == layout].sort_values("B_nT")
        equal(points.B_nT, case["B_nT"])
        assert points.N.eq(meta["N"]).all() and points.B_nT.iloc[0] == 0
        assert points.B_nT.max() == case["positive_through_nT"] < case["negative_by_nT"]
        for point in points.itertuples():
            b = point.B_nT
            rows = data[(data.layout_id==layout) & (data.B_nT==b)]
            equal(rows.m2_over_J, MASSES)
            assert rows.N.eq(meta["N"]).all() and rows.ordered_pairs.eq(1024*(meta["boundary_count"]-1)).all()
            assert rows.jackknife_file.nunique()==1
            with np.load(ROOT/rows.jackknife_file.iloc[0]) as fit:
                equal(fit["mu"],MASSES)
                assert fit["source_hash"].item()==meta["source_sha256"]
                assert fit["target_hash"].item()==meta["boundary_sha256"]
                assert fit["slots_hash"].item()==meta["slots_sha256"]
                values, reps = fit["Delta"], fit["replicates"]
                assert reps.shape == (33,1024)
                equal(rows.min_sampled_G,fit["min_G"])
            if b==0:
                base, base_reps = values, reps
            close(rows.delta,values)
            close(rows.delta_zero,base)
            close(rows.delta_se,se(reps))
            ratio = (values-base)/base
            paired = (reps-base_reps)/base_reps
            close(rows.relative_shift,ratio)
            close(rows.relative_shift_se,se(paired))
            close(point.R_N,abs(ratio).max())
            close(point.R_N_se,se(abs(paired).max(axis=0)))
            if b:
                assert point.maximizing_m2_over_J == MASSES[np.argmax(abs(ratio))]
            else:
                assert np.isnan(point.maximizing_m2_over_J) and point.n_tied_maximizers==33
    print("All 1,815 fits, 55 paired reductions and 51 displayed responses verified.")


def validate_collapse(summary, recertify):
    brackets = read(DATA / "thresholds.csv")
    assert brackets.N.nunique() == len(brackets) == 21
    if recertify:
        sys.path.insert(0,str(SCAN / "packed_radius_thresholds"))
        from thresholds import run, LAYOUT
        assert LAYOUT.resolve() == PARENT
        shells = read(SCAN / "shells.csv").set_index("R",drop=False)
    for row in brackets.itertuples():
        cert = json.loads((SCAN/"packed_radius_thresholds"/f"R{row.R:.2f}.json").read_text())
        if recertify:
            cert = run(shells.loc[row.R])
        assert cert["vertices"] == row.N and cert["boundary_sites"] == row.boundary_vertices
        assert cert["positive_through_nT"] == row.B_positive_through_nT
        assert cert["negative_by_nT"] == row.B_negative_by_nT
        assert cert["mass_zero_lambda_lower"] > 0 and cert["details"]["witness"]["inverse_upper"] < 0
        assert cert["witness_mu"] == 4 and cert["i_master"] == row.witness_i_master
        assert cert["j_master"] == row.witness_j_master
    fits = json.loads((DATA/"collapse_fit.json").read_text())
    for key, fresh in (("response_fit",fit_response(summary[summary.included_in_figure])),
                       ("matched_threshold_fit",fit_thresholds(brackets[brackets.N.isin(summary.N)])),
                       ("threshold_fit",fit_thresholds(brackets))):
        for name in ["alpha","alpha_se","covariance"]:
            close(fits[key][name],fresh[name],1e-9)
    endpoints = pd.DataFrame(fits["matched_threshold_fit"]["R_N_at_positive_endpoint"])
    assert len(endpoints) == 4
    equal(endpoints.values, summary.loc[summary.last_positive_point,endpoints.columns].values)
    inset = read(DATA/"collapse_inset.csv")
    keys = ["layout_id","N","B_nT","included_in_figure"]
    equal(inset[keys].values, summary[keys].values)
    for column, key in [("x_refit","response_fit"),("x_manuscript","manuscript"),("x_threshold","threshold_fit")]:
        expected = (summary.B_nT*1e-21/(h/(2*e)))**2 * summary.N**(2*fits[key]["alpha"])
        close(inset[column], expected, 1e-11)
    close(inset.x_threshold,summary.x_original_threshold,1e-11)
    print("Verified 21 sign brackets, both fits and all inset coordinates.")


def main(recertify):
    if not __debug__:
        raise RuntimeError("Run validation with Python assertions enabled.")
    metadata = json.loads((ROOT / "metadata/layouts.json").read_text())
    manifest = read(ROOT / "metadata/layout_manifest.csv").fillna("")
    pd.testing.assert_frame_equal(manifest, pd.DataFrame(metadata["layouts"]), check_dtype=False)
    config = json.loads((ROOT / "source/run_config.json").read_text())
    layouts = {r["layout_id"]:r for r in metadata["layouts"]}
    brackets = read(DATA / "thresholds.csv").set_index("N")
    assert sorted(r["N"] for r in layouts.values()) == sorted(brackets.index) and len(layouts) == 21
    for r in layouts.values():
        bracket = brackets.loc[r["N"]]
        assert r["rho_cut"] == bracket.R and r["boundary_count"] == bracket.boundary_vertices
    scanned = {r["layout_id"]: r for r in layouts.values() if r["included_magnetic_figure"]}
    assert sorted(r["N"] for r in scanned.values()) == SIZES
    assert set(r["layout_id"] for r in config["magnetic"]) == set(scanned)
    assert set(config["zero_field"]["device_layouts"]) == {"h435_N9737","h435_N55697"}
    assert ROOT/config["parent_layout"] == PARENT and config["parent_radius"] == 5.97
    verify_parent()
    assert config["parent_sha256"] == PARENT_SHA256
    assert config["parent_layout_id"] == "h435_N55697"
    with np.load(PARENT) as parent, np.load(RUN/"layouts_and_samples.npz") as archive, \
            np.load(ORIGINAL/"correlator_radius_search/geometry_R6p22.npz") as master:
        assert float(parent["endpoint"])==5.97 and len(parent["slots"])==55697
        for r in layouts.values():
            validate_layout(r,parent,archive,master)
    data = read(DATA/"magnetic_scaling_by_mass.csv")
    summary = read(DATA/"magnetic_max_relative_shift.csv")
    validate_zero(data)
    validate_fits(data,summary,layouts,config)
    validate_collapse(summary,recertify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recertify", action="store_true", help="Recompute all 21 sign-change brackets")
    with threadpool_limits(1):
        main(parser.parse_args().recertify)
