"""Draw the two paper figures from the exported CSVs without running the solver."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZERO_FIGURE = "witten_3d_no_field.pdf"
MAGNETIC_FIGURE = "max_abs_Rdelta_vs_B_with_collapse_inset_3D_updated.pdf"
THRESHOLD_FIGURE = "max_abs_Rdelta_vs_B_3D_threshold.pdf"
COLORS = ("#008586", "#bd7300", "#b73e6c", "#484887")


def load(name):
    return pd.read_csv(DATA / name, float_precision="round_trip")


def size_label(n):
    return r"$N=" + f"{n:,}".replace(",", "{,}") + "$"


def plot_points(ax, x, y, se, **style):
    """Check the actual line and error-bar endpoints before writing a PDF."""
    x, y, se = map(np.asarray, (x, y, se))
    container = ax.errorbar(x, y, yerr=se, **style)
    line, _, bars = container.lines
    np.testing.assert_array_equal(line.get_xdata(), x)
    np.testing.assert_array_equal(line.get_ydata(), y)
    vertical = np.asarray(bars[0].get_segments())
    np.testing.assert_array_equal(vertical[:, :, 0], np.column_stack([x, x]))
    np.testing.assert_array_equal(vertical[:, :, 1], np.column_stack([y-se, y+se]))


def zero_field(out, include_h4):
    reference = load("zero_field_reference_curves.csv")
    points = load("zero_field_scaling.csv")
    fig, ax = plt.subplots(figsize=(5.65, 3.62))
    fig.subplots_adjust(left=.177, right=.972, bottom=.183, top=.955)
    ax.tick_params(direction="in", top=True, right=True, length=5, width=1.05, pad=5)
    ax.set_axisbelow(True)
    ax.grid(ls="--", color="#e7e7e7", lw=.85)
    ax.plot(reference.m2_over_J, reference.continuum, ls="--", color="#777777",
            lw=1.35, label="continuum expression")
    ax.plot(reference.m2_over_J, reference.lattice_h2, color="#b71f24", lw=1.65,
            label=r"lattice through $h^2$" if include_h4 else "lattice correction")
    if include_h4:
        ax.plot(reference.m2_over_J, reference.lattice_isotropic_h4, color="#8b571f",
                ls="-.", lw=1.55, label=r"isotropic lattice through $h^4$")
    for i, (n, g) in enumerate(points[points.included_in_figure].groupby("N")):
        color = ("#008080", "#444881")[i]
        plot_points(ax, g.m2_over_J, g.delta, g.delta_se, fmt=("o", "s")[i],
                    mfc="none" if i == 0 else color, mec=color, mew=1., color=color,
                    ms=(5.5, 3.5)[i], elinewidth=.8, capsize=2, label=size_label(n), zorder=3+i)
    ax.set(xlim=(-.06, 4.06), ylim=(1.976, 2.493), xticks=np.arange(5), yticks=np.arange(2, 2.41, .1))
    ax.set_xlabel(r"$m^2/J$", labelpad=6, math_fontfamily="cm")
    ax.set_ylabel(r"$\Delta(m^2)$", labelpad=9, math_fontfamily="cm")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(loc="upper left", fontsize=10.3, frameon=False, handlelength=1.9, labelspacing=.24)
    fig.savefig(out / ZERO_FIGURE, metadata={"Title": "Zero-field boundary dimension on the {4,3,5} honeycomb"})
    plt.close(fig)


def magnetic(out, mode, filename=MAGNETIC_FIGURE):
    keys = ["layout_id", "N", "B_nT", "included_in_figure"]
    summary = load("magnetic_max_relative_shift.csv")
    rows = summary.merge(load("collapse_inset.csv"), on=keys, validate="one_to_one")
    assert len(rows) == len(summary) and rows.included_in_figure.sum() == 51
    params = json.loads((DATA / "collapse_fit.json").read_text())
    fit = params[{"refit":"response_fit", "manuscript":"manuscript", "threshold":"threshold_fit"}[mode]]
    fig, ax = plt.subplots(figsize=(8.4, 5.55))
    fig.subplots_adjust(left=.135, right=.978, bottom=.146, top=.975)
    inset = ax.inset_axes([.555, .113, .421, .37], zorder=6)
    for panel in (ax, inset):
        panel.set(xscale="log", yscale="log")
        panel.tick_params(which="both", direction="in", top=True, right=True)
        panel.tick_params(which="major", length=5)
        panel.tick_params(which="minor", length=2.6)
        panel.set_axisbelow(True)
    for i, (n, g) in enumerate(rows[rows.included_in_figure].groupby("N")):
        style = dict(color=COLORS[i], marker=("o","^","v","s")[i])
        assert (g.R_N > g.R_N_se).all() and (g.B_nT > 0).all()
        plot_points(ax, g.B_nT, g.R_N, g.R_N_se, label=size_label(n),
                    lw=1.6, ms=4.6, elinewidth=.85, capsize=2.2, **style)
        plot_points(inset, g["x_" + mode], g.R_N, g.R_N_se, lw=1.05,
                    ms=2.7, elinewidth=.55, capsize=.75, **style)
    ax.set(xlim=(.045, 12), ylim=(1e-7, 1.65e-2))
    ax.xaxis.set_major_locator(FixedLocator([.05, .1, .2, .5, 1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.set_xlabel(r"$\mathcal{B}\,[\mathrm{nT}]$", fontsize=19, labelpad=5)
    response_label = r"$R_N(\mathcal{B})$"
    ax.set_ylabel(response_label, fontsize=18, labelpad=6)
    ax.grid(which="major", color="#dedede", ls="--", lw=.8)
    ax.legend(loc="upper left", frameon=False, fontsize=13.2, labelspacing=.17,
              handlelength=1.6, handletextpad=.55, borderpad=.25)
    inset.grid(which="major", color="#aaa", ls=":", lw=.75)
    inset.tick_params(labelsize=10.5, pad=1.9)
    inset.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
    inset.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    symbol = r"\alpha_{-}" if mode == "threshold" else r"\alpha_{\mathrm{3D}}"
    inset.set_xlabel(r"$(a^2\mathcal{B}/\Phi_0)^2 N^{2" + symbol + "}$", fontsize=13, labelpad=.6)
    inset.set_ylabel(response_label, fontsize=13, labelpad=.6)
    inset.text(.04, .95, rf"${symbol}={fit['alpha']:.3f}\pm{fit['alpha_se']:.3f}$",
               transform=inset.transAxes, va="top", fontsize=12.5)
    fig.savefig(out / filename, metadata={"Title": f"Magnetic response and size collapse ({mode})"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT.parent / "reproduction" / "3D")
    parser.add_argument("--inset", choices=["refit", "manuscript", "threshold"], default="refit")
    parser.add_argument("--also-threshold", action="store_true",
                        help="Save a separate comparison PDF with the original threshold exponent.")
    parser.add_argument("--include-h4", action="store_true", help="Add the archived isotropic h^4 reference")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix", "font.size":13,
                         "axes.labelsize":14, "axes.linewidth":1.05, "pdf.fonttype":42})
    zero_field(args.out, args.include_h4)
    plt.rcParams.update({"font.size":14})
    magnetic(args.out, args.inset)
    if args.also_threshold:
        magnetic(args.out, "threshold", THRESHOLD_FIGURE)
        print(args.out / THRESHOLD_FIGURE)
    print(f"Verified 34 zero-field and 51 magnetic points, including error bars and inset ({args.inset}).")
    print(args.out / ZERO_FIGURE)
    print(args.out / MAGNETIC_FIGURE)


if __name__ == "__main__":
    main()
