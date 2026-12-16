#!/usr/bin/env python3
"""Reproduce the 2D figures, four response curves, and fitted collapse."""

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"source"/"packed_hyperbolic_standalone"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"figures")
    parser.add_argument("--data-output", type=Path, default=ROOT/"data")
    parser.add_argument("--results", type=Path,
                        help="directory containing all four shift_N*.csv overrides")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="hyperbolic-2d-mpl-") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("XDG_CACHE_HOME", cache)
        from packed_hyperbolic.magnetic import export_tables
        from packed_hyperbolic.figures import render_all
        fit = export_tables(args.data_output, args.results)
        render_all(args.output, args.results)
    print(f"Four-size collapse: alpha={fit['alpha']:.6f} +/- "
          f"{fit['alpha_standard_error']:.6f}; {fit['points']} points")
    print(f"Figures: {args.output.resolve()}")
    print(f"Data and fit provenance: {args.data_output.resolve()}")


if __name__ == "__main__":
    main()
