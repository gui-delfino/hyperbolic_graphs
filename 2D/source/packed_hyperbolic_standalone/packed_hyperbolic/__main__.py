"""Command line for plotting, packing wires, and replaying calculations."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    plot = sub.add_parser("plots",help="export the three figures from the supplied tables")
    plot.add_argument("--output",type=Path,default=Path("figures"))
    plot.add_argument("--results",type=Path,help="prefer recomputed tables from this directory")
    pack = sub.add_parser("compactify",help="restrict the reference wiring and close the empty slots")
    pack.add_argument("--radius",type=float,required=True)
    pack.add_argument("--output",type=Path,default=Path("packed_layout"))
    fit = sub.add_parser("recompute",help="rerun the boundary-correlator fits from the packed graph")
    fit.add_argument("--system-size",choices=(10001,100711,191421,282131),type=int,required=True)
    fit.add_argument("--sources",type=int,default=512)
    fit.add_argument("--first-fields",type=int,help="include only the first N fields for a quick run")
    fit.add_argument("--output",type=Path,default=Path("recomputed"))
    verify = sub.add_parser("verify",help="verify the matrix and replay the field-threshold certificates")
    verify.add_argument("--radius",nargs="+",type=float,help="verify only the listed radii")
    verify.add_argument("--matrix-only",action="store_true",help="skip field certificate checks")
    verify.add_argument("--full-dense",action="store_true",help="stream-check every entry of the dense array")
    args = parser.parse_args(argv)

    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    if args.command=="plots":
        with TemporaryDirectory(prefix="packed-mpl-") as cache:
            os.environ.setdefault("MPLCONFIGDIR",cache)
            os.environ.setdefault("XDG_CACHE_HOME",cache)
            from .figures import render_all
            render_all(args.output,args.results)
        print(f"Saved figures in {args.output.resolve()}")
    elif args.command=="compactify":
        from .layout import compactify
        try:
            layout = compactify(args.radius)
        except ValueError as exc:
            parser.error(str(exc))
        layout.save(args.output)
        matrix = layout.matrix()
        print(f"R={layout.radius:g}: {layout.vertices:,} wires, {matrix.nnz:,} junctions, "
              f"{matrix.shape}, longest wire {layout.longest_wire_um():,} µm")
    elif args.command=="recompute":
        from .fits import recompute
        if not 2<=args.sources<=512 or (args.first_fields is not None and args.first_fields<2):
            parser.error("Use between 2 and 512 sources, and at least 2 fields")
        recompute(args.system_size,args.output,args.sources,args.first_fields)
    else:
        from .verify import verify_matrix,verify_thresholds
        verify_matrix(args.full_dense)
        if not args.matrix_only:
            verify_thresholds(args.radius or ())


if __name__=="__main__":
    main()
