"""Validate the four response tables and fit the dimensionless collapse.

Every fit is computed from the supplied numerical rows, never from a stored
image or a hard-coded manuscript exponent. B_nT is converted to tesla.
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from .layout import DATA

SIZES = (10001, 100711, 191421, 282131)
PHI0_WB = 6.62607015e-34/(2*1.602176634e-19)
PITCH_M = 1e-6
FLUX_PER_NT = PITCH_M**2*1e-9/PHI0_WB
REFERENCE_N = 10000.


def response_path(size, results=None):
    return (Path(results) if results is not None else DATA)/f"shift_N{size}.csv"


def response_table(size, results=None):
    """Read an exact-size table, failing clearly rather than dropping curves."""
    path = response_path(size, results)
    if not path.is_file():
        raise FileNotFoundError(f"Missing magnetic-response table for N={size}: {path}")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"B_nT", "max_abs_R_delta", "paired_source_jackknife_se",
                    "maximizing_m2_over_J", "n_masses", "n_sources"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Invalid response schema in {path}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"Need a zero-field row and positive-field rows in {path}")
    numeric = np.array([[float(row[key]) for key in
                         ("B_nT", "max_abs_R_delta", "paired_source_jackknife_se")]
                        for row in rows])
    if not np.isfinite(numeric).all() or (numeric < 0).any():
        raise ValueError(f"Nonfinite or negative response values in {path}")
    if not np.all(np.diff(numeric[:, 0]) > 0):
        raise ValueError(f"Fields must be distinct and increasing in {path}")
    if not np.array_equal(numeric[0], [0., 0., 0.]):
        raise ValueError(f"Expected a zero-field baseline in {path}")
    if (numeric[1:, 1:] <= 0).any():
        raise ValueError(f"Positive-field changes and standard errors must be positive in {path}")
    for row in rows:
        if int(row["n_masses"]) < 1 or int(row["n_sources"]) < 2:
            raise ValueError(f"Invalid sampling counts in {path}")
        if row["maximizing_m2_over_J"] != "all":
            mass = float(row["maximizing_m2_over_J"])
            if not np.isfinite(mass) or not 0 <= mass <= 4:
                raise ValueError(f"Maximizing mass outside [0,4] in {path}")
    return rows


def fit_collapse(results=None):
    """Weighted nonlinear fit of R=gamma*(a^2 B/Phi0)^2*N^(2 alpha).

    The confidence estimate is a local covariance diagnostic, inflated by
    reduced chi-square. Shared source samples correlate fields and masses;
    this estimate is not a full covariance-aware or bootstrap interval.
    """
    fit_rows = []
    inputs = {}
    for size in SIZES:
        rows = response_table(size, results)
        for row in rows[1:]:
            fit_rows.append((size, float(row["B_nT"]),
                             float(row["max_abs_R_delta"]),
                             float(row["paired_source_jackknife_se"])))
        path = response_path(size, results)
        inputs[str(size)] = {
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "positive_field_rows": len(rows)-1,
            "field_min_nT": float(rows[1]["B_nT"]),
            "field_max_nT": float(rows[-1]["B_nT"]),
        }
    n, b, y, error = np.array(fit_rows).T

    def model(x, amplitude, alpha):
        count, field = x
        return amplitude*(FLUX_PER_NT*field)**2*(count/REFERENCE_N)**(2*alpha)

    alpha0 = 1.25
    amplitude0 = np.median(y/((FLUX_PER_NT*b)**2*(n/REFERENCE_N)**(2*alpha0)))
    parameters, covariance = curve_fit(
        model, (n, b), y, p0=(amplitude0, alpha0), sigma=error,
        absolute_sigma=True, bounds=([0., 0.], [np.inf, 5.]),
        method="trf", x_scale="jac", max_nfev=100000,
        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    amplitude, alpha = map(float, parameters)
    residual = (y-model((n, b), *parameters))/error
    chi2 = float(residual@residual)
    dof = len(y)-2
    scale = max(1., chi2/dof)
    covariance = covariance*scale
    gamma = amplitude/REFERENCE_N**(2*alpha)
    gradient = np.array([gamma/amplitude, -2*np.log(REFERENCE_N)*gamma])
    return {
        "model": "R_N(B) = gamma * (pitch_m^2 * B_T / Phi0_Wb)^2 * N^(2*alpha)",
        "method": "weighted nonlinear least squares on all positive-field rows",
        "alpha": alpha,
        "alpha_standard_error": float(np.sqrt(covariance[1, 1])),
        "gamma": gamma,
        "gamma_standard_error": float(np.sqrt(gradient@covariance@gradient)),
        "amplitude_at_reference_N": amplitude,
        "reference_N": REFERENCE_N,
        "chi_square": chi2,
        "degrees_of_freedom": dof,
        "reduced_chi_square": chi2/dof,
        "covariance_scale": scale,
        "covariance_amplitude_alpha": covariance.tolist(),
        "points": len(y),
        "pitch_m": PITCH_M,
        "Phi0_Wb": PHI0_WB,
        "sizes": list(SIZES),
        "inputs": inputs,
        "uncertainty_note": "Local covariance scaled by max(1,chi2/dof); correlations between field rows are not modeled.",
    }


def export_tables(directory, results=None):
    """Export plot-ready rows, fitted parameters, and dimensionless abscissae."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fit = fit_collapse(results)
    rows = []
    for size in SIZES:
        for original in response_table(size, results):
            row = dict(N=size, **original)
            row["collapse_x"] = (FLUX_PER_NT*float(row["B_nT"]))**2*size**(2*fit["alpha"])
            rows.append(row)
    for name in ("magnetic_max_relative_shift.csv", "collapse_inset.csv"):
        with (directory/name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (directory/"collapse_fit.json").write_text(json.dumps(fit, indent=2)+"\n")
    return fit
