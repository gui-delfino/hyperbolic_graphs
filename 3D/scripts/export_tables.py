"""Export the two figure datasets from the original {4,3,5} numerical runs."""
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from export_layouts import PARENT, PARENT_SHA256, verify_parent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCAN = ROOT / "source/original/r597_witten_scan"
FIELD = SCAN / "field_collapse_3d"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def reference_curves(mu):
    """Same positive-branch inversion as compute_three_magnetic_figures.h3_lattice_delta."""
    h2 = 1 / np.sqrt(5.)
    target = mu / (8 * h2)
    result = {"m2_over_J": mu, "continuum": 1 + np.sqrt(1 + target)}
    for order, name in [(1, "lattice_h2"), (2, "lattice_isotropic_h4")]:
        lo = np.zeros_like(target)
        hi = np.maximum(1., target)
        for _ in range(80):
            x = (lo + hi) / 2
            value = x + h2*x*(x + 2)/5
            if order == 2:
                value += h2**2 * (2*x**3 + 20*x**2 + 27*x)/105
            lo, hi = np.where(value < target, x, lo), np.where(value < target, hi, x)
        result[name] = 1 + np.sqrt(1 + (lo + hi)/2)
    return pd.DataFrame(result)


def export_zero():
    """Use the direct zero-field fits of the same four-device simulation as the response."""
    old = read(SCAN / "packed_9737_comparison/witten_data.csv")
    data = read(DATA / "magnetic_scaling_by_mass.csv")
    zero = data[(data.B_nT == 0) & data.N.isin([9737, 55697])].copy()
    zero = zero[["layout_id", "N", "rho_cut", "m2_over_J", "delta", "delta_se", "sources",
                 "boundary_vertices", "ordered_pairs", "jackknife_file"]]
    zero["fit_window"] = "all distinct source-target pairs"
    zero["uncertainty"] = "delete-one-source jackknife"
    old = old.rename(columns={"n_vertices":"N", "mu":"m2_over_J", "Delta":"archived_delta",
                              "Delta_jackknife_stderr":"archived_delta_se", "displayed":"included_in_figure"})
    zero["included_in_figure"] = zero.m2_over_J.isin(np.arange(17)/4)
    np.testing.assert_array_equal(zero.included_in_figure, old.included_in_figure)
    check = zero[["layout_id","N","m2_over_J","delta","delta_se"]].merge(
        old[["N","m2_over_J","archived_delta","archived_delta_se"]], on=["N","m2_over_J"],
        validate="one_to_one")
    assert len(zero) == len(check) == 66
    for name in ("delta", "delta_se"):
        check[name + "_difference"] = check[name] - check["archived_" + name]
        assert check[name + "_difference"].abs().max() < 1e-11
    zero.to_csv(DATA / "zero_field_scaling.csv", index=False)
    check.to_csv(DATA / "zero_field_archive_check.csv", index=False)
    reference_curves(np.linspace(0., 4., 501)).to_csv(DATA / "zero_field_reference_curves.csv", index=False)


def export_magnetic():
    fields = read(FIELD / "field_summary.csv").rename(columns={
        "Y": "R_N", "Y_se": "R_N_se", "R": "rho_cut", "x": "x_original_threshold",
    })
    per_mass = read(FIELD / "per_mass.csv").rename(columns={
        "R": "rho_cut", "Delta": "delta", "Delta_se": "delta_se", "Delta0": "delta_zero",
        "R_delta": "relative_shift", "R_delta_se": "relative_shift_se",
    })
    for table in (per_mass, fields):
        table.insert(0, "layout_id", "h435_N" + table.N.astype(str))
    fields["included_in_figure"] = fields.B_nT > 0
    fields["last_positive_point"] = fields.B_nT == fields.groupby("N").B_nT.transform("max")
    per_mass["in_maximum"] = True
    per_mass["field_in_figure"] = per_mass.B_nT > 0
    per_mass["jackknife_file"] = [
        f"source/original/r597_witten_scan/field_collapse_3d/fits/R{r:.2f}_B{b:.5f}.npz"
        for r, b in zip(per_mass.rho_cut, per_mass.B_nT)
    ]
    fields.to_csv(DATA / "magnetic_max_relative_shift.csv", index=False)
    per_mass.to_csv(DATA / "magnetic_scaling_by_mass.csv", index=False)
    copyfile(FIELD / "thresholds.csv", DATA / "thresholds.csv")
    return fields


def export_config(fields):
    config = {
        "parent_layout": PARENT.relative_to(ROOT).as_posix(),
        "parent_sha256": PARENT_SHA256,
        "parent_radius": 5.97, "parent_layout_id": "h435_N55697",
        "parent_search_history": {
            "scope": "Upstream loop-area search, recorded for provenance. Reproduction starts with the frozen parent.",
            "search_script": "source/original/r520_followup/targeted/target.py",
            "seed": 32943, "epoch": 6, "shrink": 0.0, "inner": 30000.0, "outer": 30000.0,
            "outer_shrink": 1.0, "outer_shrink_origin": "default in target.py",
            "trim_script": "source/original/r520_followup/targeted/trim.py",
            "trim_radius": 5.97,
        },
        "construction": "Induced balls, stable rank of inherited row and column slots, freeze, Coulomb projection.",
        "honeycomb": "{4,3,5}", "length_unit": "hyperbolic curvature radius",
        "mass_grid_m2_over_J": (np.arange(33)/8).tolist(),
        "boundary": {"fraction_target": 0.873, "round_rho_decimals": 7,
                     "rule": "nearest complete-shell population, midpoint between adjoining shells"},
        "readout": {"sources": 1024, "window": "all boundary targets except self",
                    "source_ids": "layouts/vertices_<layout_id>.npz:source_ids",
                    "target_ids": "layouts/vertices_<layout_id>.npz:boundary_ids",
                    "regression": "pooled OLS of log G with intercept on log(d_boundary^2)",
                    "standard_error": "delete one source, paired across fields and masses"},
        "model": {"name": "fixed-reference quadratic Gaussian", "bulk_degree": 12,
                  "normalization": "G = 0.01 K^-1", "field_direction": "+z perpendicular to wire plane",
                  "wire_pitch_um": 1, "weights": "cos(B_nT * phase_per_nT)",
                  "pin_diagonal": "12 - degree + m2_over_J"},
        "zero_field": {
            "table": "data/zero_field_scaling.csv", "B_nT": [0.0],
            "device_layouts": ["h435_N9737", "h435_N55697"],
            "display_grid": (np.arange(17)/4).tolist(), "reference_grid": "linspace(0,4,501)",
            "origin": "source/original/r597_witten_scan/field_collapse_3d/per_mass.csv",
            "comparison_only": "source/original/r597_witten_scan/packed_9737_comparison/witten_data.csv",
        },
        "magnetic": [],
    }
    for n, g in fields.groupby("N"):
        r = float(g.rho_cut.iloc[0])
        cert_path = SCAN / "packed_radius_thresholds" / f"R{r:.2f}.json"
        cert = json.loads(cert_path.read_text())
        assert g.B_nT.max() == cert["positive_through_nT"]
        config["magnetic"].append({
            "layout_id": f"h435_N{n}", "N": int(n), "rho_cut": r,
            "B_nT": g.B_nT.tolist(), "block_size": 48, "predictor_cache_mib": 400,
            "positive_through_nT": cert["positive_through_nT"],
            "negative_by_nT": cert["negative_by_nT"],
            "certificate": cert_path.relative_to(ROOT).as_posix(),
            "origin": "source/original/r597_witten_scan/field_collapse_3d/per_mass.csv",
        })
    (ROOT / "source/run_config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    export_config(export_magnetic())
    export_zero()
