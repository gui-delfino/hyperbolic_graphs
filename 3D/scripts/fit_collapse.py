"""Fit the four response curves and the historic 21-size sign thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import e, h
from scipy.optimize import curve_fit

DATA = Path(__file__).resolve().parents[1] / "data"
PHI0 = h / (2 * e)
PITCH_M = 1.0e-6
N_REF = 10_000
MANUSCRIPT_ALPHA = 1.281


def response_model(inputs, amplitude, alpha):
    field_nt, size = inputs
    return amplitude * field_nt**2 * (size / N_REF) ** (2 * alpha)


def response_jacobian(inputs, amplitude, alpha):
    shape = response_model(inputs, 1.0, alpha)
    return np.column_stack((shape, 2 * np.log(inputs[1] / N_REF) * amplitude * shape))


def fit_response(points):
    """Use the plotted error bars as relative weights on the original response scale."""
    field = points.B_nT.to_numpy()
    size = points.N.to_numpy()
    response = points.R_N.to_numpy()
    sigma = points.R_N_se.to_numpy()
    if not np.all(np.isfinite([field, size, response, sigma])) or np.min(sigma) <= 0:
        raise ValueError("Each fitted point must have finite values and positive uncertainty.")

    inputs = (field, size)
    parameters, _ = curve_fit(
        response_model, inputs, response, sigma=sigma, p0=(1e-4, 1.0),
        jac=response_jacobian, absolute_sigma=True, ftol=1e-13, xtol=1e-13,
    )
    amplitude, alpha = parameters
    residuals = (response - response_model(inputs, *parameters)) / sigma
    chi2 = float(residuals @ residuals)
    dof = len(points) - len(parameters)
    jac = response_jacobian(inputs, *parameters) / sigma[:, None]
    nominal_cov = np.linalg.inv(jac.T @ jac)
    covariance = nominal_cov * (chi2 / dof)
    selection = [
        dict(layout_id=str(key), N=int(group.N.iloc[0]), B_nT=group.B_nT.tolist())
        for key, group in points.groupby("layout_id", sort=False)
    ]
    return dict(
        source="magnetic_max_relative_shift.csv",
        selection="All included_in_figure rows with B_nT > 0. Zero-field shifts vanish by construction.",
        points=selection, n_points=len(points), N_range=[int(size.min()), int(size.max())],
        B_nT_range=[float(field.min()), float(field.max())],
        model="R_N = C * (B / 1 nT)^2 * (N / 10000)^(2 alpha)",
        method="Nonlinear least squares on R_N, with a shared amplitude and fixed field exponent 2.",
        weighting="Diagonal inverse variance 1 / R_N_se^2 using the paired source-jackknife errors.",
        parameter_order=["C", "alpha"], C=amplitude, C_se=np.sqrt(covariance[0, 0]),
        alpha=alpha, alpha_se=np.sqrt(covariance[1, 1]),
        covariance=covariance.tolist(), chi2=chi2, degrees_of_freedom=dof, reduced_chi2=chi2 / dof,
        covariance_method=(
            "Inverse weighted normal matrix at the optimum times chi2 / degrees_of_freedom. "
            "The reported standard errors are model-based. Fields share sources within each "
            "layout and their cross-field correlations are omitted from this diagonal fit."
        ),
        unscaled_covariance=nominal_cov.tolist(), unscaled_alpha_se=np.sqrt(nominal_cov[1, 1]),
        amplitude_in_R_equals_A_times_x=amplitude / ((PITCH_M**2 * 1e-9 / PHI0)**2 * N_REF**(2 * alpha)),
    )


def fit_thresholds(rows):
    """Reproduce the separate exponent used in the original archived 3D plot."""
    low = rows.B_positive_through_nT.to_numpy()
    high = rows.B_negative_by_nT.to_numpy()
    if not np.all((low > 0) & (high > low)):
        raise ValueError("Invalid field threshold brackets.")
    log_size = np.log(rows.N.to_numpy() / N_REF)
    design = np.column_stack((np.ones(len(rows)), -log_size))
    log_field = np.log((low + high) / 2)
    params = np.linalg.lstsq(design, log_field, rcond=None)[0]
    residual = log_field - design @ params
    variance = (residual @ residual) / (len(rows) - 2)
    covariance = variance * np.linalg.inv(design.T @ design)
    return dict(
        source="thresholds.csv", selection="Every row, using each certified bracket midpoint.",
        N=rows.N.tolist(), n_points=len(rows),
        N_range=[int(rows.N.min()), int(rows.N.max())],
        B_nT_range=[float(low.min()), float(high.max())],
        model="ln(B_minus / 1 nT) = intercept - alpha * ln(N / 10000)",
        method="Ordinary least squares in natural log coordinates.",
        weighting="Equal weight for each graph size.",
        parameter_order=["intercept", "alpha"], intercept=params[0],
        intercept_se=np.sqrt(covariance[0, 0]), field_at_N10000_nT=np.exp(params[0]),
        alpha=params[1], alpha_se=np.sqrt(covariance[1, 1]), covariance=covariance.tolist(),
        covariance_method="Inverse normal matrix times residual sum of squares divided by n_points - 2.",
        R_squared=1 - (residual @ residual) / np.sum((log_field - log_field.mean())**2),
    )


def main(data_dir):
    frame = pd.read_csv(data_dir / "magnetic_max_relative_shift.csv", float_precision="round_trip")
    included = frame.included_in_figure.astype(str).str.lower().isin(["true", "1"])
    points = frame.loc[included & (frame.B_nT > 0)].sort_values(["N", "B_nT"])
    if points.duplicated(["layout_id", "B_nT"]).any():
        raise ValueError("Duplicate size-field point in response fit.")
    response = fit_response(points)
    brackets = pd.read_csv(data_dir / "thresholds.csv", float_precision="round_trip")
    thresholds = fit_thresholds(brackets)
    matched = fit_thresholds(brackets[brackets.N.isin(points.N)])
    matched["selection"] = "Bracket midpoints for just the four sizes in the response fit."
    last = points.groupby("N", sort=True).tail(1)
    matched["R_N_at_positive_endpoint"] = [
        dict(N=int(row.N), B_nT=row.B_nT, R_N=row.R_N, R_N_se=row.R_N_se)
        for row in last.itertuples()
    ]
    inset = frame[["layout_id", "N", "B_nT", "included_in_figure"]].copy()
    flux_ratio = PITCH_M**2 * inset.B_nT * 1e-9 / PHI0
    exponents = {
        "x_refit": response["alpha"],
        "x_manuscript": MANUSCRIPT_ALPHA,
        "x_threshold": thresholds["alpha"],
    }
    for column, exponent in exponents.items():
        inset[column] = flux_ratio**2 * np.float_power(inset.N, 2 * exponent)
    result = dict(
        manuscript=dict(
            alpha=MANUSCRIPT_ALPHA, alpha_se=0.008,
            provenance="Reported fit to points and error bars recovered from the vector figure.",
            comparison=(
                "The linear-response-scale fit is a reconstruction from the run tables. "
                "It matches the reported exponent and error after rounding. The vector extraction "
                "code, recovered points and its covariance were unavailable."
            ),
        ),
        response_fit=response, threshold_fit=thresholds, matched_threshold_fit=matched,
        interpretation=(
            "alpha_3D describes the size dependence of the magnitude of the fitted dimension shift. "
            "alpha_minus describes the first sign change of any boundary pair. "
            "The dimension shift at that field need not be constant across sizes."
        ),
        inset=dict(
            file="collapse_inset.csv", formula="x = (a^2 * B_T / Phi0)^2 * N^(2 alpha)",
            exponents=exponents, a_m=PITCH_M, area_m2=PITCH_M**2, Phi0_Wb=PHI0,
            flux_quantum="h/(2e)", field_conversion="B_T = 1e-9 * B_nT",
            normalization="One physical wire-grid cell a^2 with perpendicular field. No 2 pi in x.",
            x_refit="Original numerical response fit at full precision.",
            x_manuscript="Reported manuscript exponent at the supplied three-decimal precision.",
            x_threshold="Archived 3D analysis using the separate sign-threshold exponent.",
        ),
    )
    inset.to_csv(data_dir / "collapse_inset.csv", index=False)
    (data_dir / "collapse_fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Response alpha = {response['alpha']:.8f} +/- {response['alpha_se']:.8f}")
    print(f"Threshold alpha = {thresholds['alpha']:.8f} +/- {thresholds['alpha_se']:.8f}")
    print(f"Four-size threshold alpha = {matched['alpha']:.8f} +/- {matched['alpha_se']:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    main(parser.parse_args().data_dir)
