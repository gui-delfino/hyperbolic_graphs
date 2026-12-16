"""Recompute zero-field fits and paired fractional shifts from the junctions."""

import csv
import itertools
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _numerics as kernels
from .layout import DATA, REFERENCE_RADIUS, compactify

RADII = {10001:8.515, 54986:10.2271165567,
         99981:10.8172677369, 140011:REFERENCE_RADIUS}
# Intermediate runs were not included in the original public archive. These
# explicit replacement grids stay below the nonnegative-bond field bound.
REPLAY_FIELDS = {
    54986: [0., .5, 1., 1.5, 2., 3., 4., 5., 6., 8., 10., 12., 14.],
    99981: [0., .5, 1., 1.5, 2., 3., 4., 5., 6., 7., 8.],
}
TEMPLATE_MASSES = np.arange(1,12)/np.sqrt(8.)
MASSES = np.unique(np.r_[[0.,.25,.5,1.,2.25,4.],TEMPLATE_MASSES])


def write_rows(path, rows):
    with Path(path).open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recompute(size, output, n_sources=512, first_fields=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layout = compactify(RADII[size])
    if layout.vertices != size:
        raise ArithmeticError("The reference graph has an unexpected vertex count")
    table = DATA/f"shift_N{size}.csv"
    if table.exists():
        with table.open(newline="") as file:
            field = np.array([float(row["B_nT"]) for row in csv.DictReader(file)])
    else:
        field = np.array(REPLAY_FIELDS[size], dtype=float)
    if first_fields is not None:
        field = field[:first_fields]
    edges = layout.edges
    phase,phase_info = kernels.coulomb_phases(
        edges,layout.faces,layout.slot_um,layout.family==0,layout.radius)
    with (DATA/"thresholds.csv").open(newline="") as file:
        certificate = next((row for row in csv.DictReader(file)
                            if int(row["vertices"]) == size), None)
    if certificate is not None:
        bound = float(certificate["all_pairs_positive_through_nT"])
        bound_method = "archived all-pairs positivity certificate"
    else:
        # Positive cosine weights and exterior Dirichlet pinning give an
        # irreducible positive-definite M-matrix, hence a positive inverse.
        # Reserve a strict margin and include the computed phase error bound.
        peak = np.max(np.abs(phase))+phase_info["edge_phase_error_bound_rad"]
        bound = .99*np.pi/(2*peak)
        bound_method = "strictly positive cosine weights with Dirichlet pinning"
    if field.max()>bound:
        raise ArithmeticError(
            f"Requested field {field.max():g} nT exceeds the positive range "
            f"{bound:g} nT ({bound_method})")
    pin = 5.-np.bincount(edges.ravel(),minlength=size)
    rho,theta,boundary = layout.rho,layout.theta,layout.boundary()
    sources,_ = kernels.plan_witten_sample(boundary,theta,n_sources)
    field_weights = [np.cos(b*phase) for b in field]
    jobs = list(itertools.product(range(len(field)),range(len(MASSES))))
    delta = np.zeros((len(field),len(MASSES)))
    source_error = np.zeros_like(delta)
    replicates = np.zeros(delta.shape+(len(sources),))
    targets = [boundary[boundary!=s] for s in sources]

    # Four sparse factors are held at once to reuse each angular predictor.
    # No dense covariance is formed. The console entry point uses one BLAS thread.
    with TemporaryDirectory(prefix="packed-hyperbolic-") as temp:
        work = Path(temp)
        solvers = [kernels.GreenSolver(edges,theta,work_dir=work) for _ in range(4)]
        try:
            for offset in range(0,len(jobs),len(solvers)):
                batch = jobs[offset:offset+len(solvers)]
                moments = np.empty((len(batch),len(sources),6))
                for solver,(bi,mi) in zip(solvers,batch):
                    solver.factor(field_weights[bi],pin,MASSES[mi])
                for si,(s,t) in enumerate(zip(sources,targets)):
                    x = kernels.witten_x(s,t,theta,rho)-14.
                    sx,sxx = x.sum(),x@x
                    for j,solver in enumerate(solvers[:len(batch)]):
                        g = solver.column(int(s))[t]
                        if np.min(g)<=0:
                            raise ArithmeticError("Nonpositive covariance in the certified fit range")
                        y = np.log(g)
                        moments[j,si] = len(t),sx,y.sum(),sxx,x@y,y@y
                for (bi,mi),stats in zip(batch,moments):
                    fit,leave_one = kernels.fit_witten(stats)
                    delta[bi,mi] = fit["delta"]
                    source_error[bi,mi] = fit["jackknife_se"]
                    replicates[bi,mi] = leave_one
                if offset%32 == 0 or offset+len(batch)==len(jobs):
                    print(f"{size:,} vertices: {offset+len(batch)}/{len(jobs)} fits",flush=True)
        finally:
            for solver in solvers:
                solver.close()

    zero = []
    for mu in TEMPLATE_MASSES:
        j = int(np.flatnonzero(MASSES==mu)[0])
        zero.append(dict(m2_over_J=mu,delta=delta[0,j],source_jackknife_se=source_error[0,j]))
    shift = []
    by_mass = []
    for i,b in enumerate(field):
        fraction = (delta[i]-delta[0])/delta[0]
        leave_one = (replicates[i]-replicates[0])/replicates[0]
        best = int(np.argmax(abs(fraction)))
        shift.append(dict(B_nT=b,max_abs_R_delta=abs(fraction[best]),
                          paired_source_jackknife_se=kernels._witten_jackknife(abs(leave_one).max(axis=0)),
                          maximizing_m2_over_J=MASSES[best] if b else "all",
                          n_masses=len(MASSES),n_sources=len(sources)))
        for k,mu in enumerate(MASSES):
            by_mass.append(dict(B_nT=b,m2_over_J=mu,delta=delta[i,k],
                source_jackknife_se=source_error[i,k],R_delta=fraction[k]))
    write_rows(output/f"zero_field_N{size}.csv",zero)
    write_rows(output/f"shift_N{size}.csv",shift)
    write_rows(output/f"fits_N{size}.csv",by_mass)
    info = dict(radius=layout.radius, vertices=size, sources=len(sources), boundary=len(boundary),
                source_seed=20261206, source_vertex_ids=sources.tolist(),
                field_nT=field.tolist(), masses=MASSES.tolist(), positive_through_nT=bound,
                positivity_method=bound_method, phase_diagnostics=phase_info,
                reference_graph_sha256=hashlib.sha256((DATA/"reference_graph.npz").read_bytes()).hexdigest(),
                provenance="fresh solver replay; not recovered original intermediate-run data")
    (output/f"fit_metadata_N{size}.json").write_text(json.dumps(info,indent=2)+"\n")
