"""Render the two publication figures from the saved fit tables."""

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
PDF_DIR = HERE.parents[1] / "output" / "pdf" / "packed_R11p1546"
SHIFT_DIR = HERE / "field_scan" / "results"
ZERO_DIR = HERE / "results"
COLOR = "#008080"

sys.path.insert(0, str(HERE.parent / "witten_scan"))
from witten_45_standalone import witten_reference


def load_table(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def paper_axes():
    matplotlib.rcParams.update({
        "font.family": "STIXGeneral",
        "font.weight": "normal",
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.labelweight": "normal",
        "axes.linewidth": 1.05,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.65, 3.62))
    fig.subplots_adjust(left=.177, right=.972, bottom=.183, top=.884)
    ax.tick_params(top=True, right=True, direction="in", length=5, width=1.05, pad=5)
    ax.xaxis.label.set_math_fontfamily("cm")
    ax.yaxis.label.set_math_fontfamily("cm")
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 9
    ax.set_axisbelow(True)
    ax.grid(ls="--", color="#e7e7e7", lw=.85)
    return fig, ax


def export(fig, directory, stem):
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_DIR / f"{stem}.pdf", facecolor="white")
    fig.savefig(directory / f"{stem}.svg", facecolor="white")
    fig.savefig(directory / f"{stem}.png", facecolor="white", dpi=240)
    plt.close(fig)


def plot_zero_field(rows):
    fig, ax = paper_axes()
    fig.subplots_adjust(top=.955)
    mass = np.linspace(0., 4., 501)
    h_squared = (np.sqrt(5.) - 1.) / 4.
    continuum = .5 + np.sqrt(.25 + mass / (5. * h_squared))
    ax.plot(mass, continuum, ls="--", color="#737373", lw=1.4, label="continuum expression")
    ax.plot(mass, witten_reference(mass), color="#b71f24", lw=1.65, label="lattice correction")
    ax.errorbar(
        [float(row["m2_over_J"]) for row in rows],
        [float(row["delta"]) for row in rows],
        yerr=[float(row["source_jackknife_se"]) for row in rows],
        fmt="o", color=COLOR, ms=4.5, capsize=2.5, elinewidth=.9, label="numerical data",
    )
    ax.set(
        xlim=(0., 4.), ylim=(.94, 2.245), xticks=np.arange(5),
        yticks=np.arange(1., 2.201, .2), xlabel=r"$m^2/J$", ylabel=r"$\Delta(m^2)$",
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(loc="upper left", fontsize=11.7, handlelength=2., frameon=False, labelspacing=.2)
    export(fig, ZERO_DIR, "zero_field_witten_template")


def plot_fractional_shift(rows):
    fig, ax = paper_axes()
    field = [float(row["B_nT"]) for row in rows]
    values = [float(row["max_abs_R_delta"]) for row in rows]
    errors = [float(row["paired_source_jackknife_se"]) for row in rows]
    ax.axvspan(6.35410, 6.5, color="#c5c5c5", lw=0)
    ax.errorbar(
        field, values, yerr=errors, fmt="o-", color=COLOR, ms=3.8, lw=1.5,
        capsize=2.5, elinewidth=.85, zorder=3,
    )
    ax.set(
        xlim=(0., 6.5), ylim=(0., .00455), xticks=[0, 1, 2, 3, 4, 5, 6, 6.5],
        yticks=np.arange(0., .0041, .001), xlabel=r"$\mathcal{B}\,[\mathrm{nT}]$",
        ylabel=r"$\underset{m^2}{\mathrm{max}}\,\left|R_{\Delta}(m^2,\mathcal{B})\right|$",
    )
    ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    scale = ScalarFormatter(useMathText=True)
    scale.set_powerlimits((-3, -3))
    ax.yaxis.set_major_formatter(scale)
    export(fig, SHIFT_DIR, "max_fractional_shift")


if __name__ == "__main__":
    plot_zero_field(load_table(ZERO_DIR / "zero_field_witten_template.csv"))
    plot_fractional_shift(load_table(SHIFT_DIR / "max_fractional_shift.csv"))
