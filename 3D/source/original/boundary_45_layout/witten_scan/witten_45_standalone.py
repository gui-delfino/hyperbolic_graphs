#!/usr/bin/env python3
"""Reproduce the centre-out {4,5} Witten scan directly from the frozen device.

Run: python3 witten_45_standalone.py --output my_witten_run
Quick independent repeat: python3 witten_45_standalone.py --radii 4 13.25 --masses 2.25 --sources 8 --output quick_scan
Requires Python 3.9+, NumPy, SciPy, and a C++17 compiler (macOS or Linux);
Matplotlib is optional with --no-plots. One CPU worker. No network or project
imports. The compact graph, slot-order and sparse LDL kernels are included as
readable source at the bottom of this file and compiled in a temporary folder.
No correlators or experimental fit results are inputs. The one stored digest
identifies the previously delivered slot assignment. --layout-zip ZIP can
read that assignment directly if floating angular tie-breaks on another
platform produce different slots. The radius always cuts the SAME endpoint
layout. Smaller balls recompute their field phases, degrees and boundary pins.

Observable: G/(T/J)=K^-1. At B=0, K=(5+mu)I-A. At 1 nT K is the projected
cosine-weighted Laplacian + diag(5-degree+mu). The fit is an unweighted
angular/radial log fit over all retained nonself directed pairs. The analytic
fourth-order Witten curve is independent of B; the two fits use solved data.
"""
import argparse
import csv
import gc
import gzip
import hashlib
import io
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

for _name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
              "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np

MASTER_R = 13.25
SLOT_SHA = "eae2587e9148fcb2d10e947331000ee4fc102461763ff92ba44bdaacc289239e"


def raw(directory, filename, dtype, width=1):
    a = np.memmap(directory / filename, mode="r", dtype=dtype)
    return a.reshape(-1, width) if width != 1 else a


def compile_program(directory, name, source):
    cpp = directory / (name + ".cpp")
    cpp.write_text(source)
    executable = directory / name
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp),
                    "-o", str(executable)], check=True, timeout=90)
    return executable


def time_cutoff(r):
    # (cosh(r)-1)*sqrt(5)/2. Check the last included and first rejected exact
    # keys separately after building the graph; all internal ties are exact.
    with localcontext() as c:
        c.prec=65
        rd=Decimal(str(r))
        return ((rd.exp()+(-rd).exp())/2-1)*Decimal(5).sqrt()/2


def decimal_key(a,b):
    with localcontext() as c:
        c.prec=65
        return Decimal(int(a))+Decimal(int(b))*(1+Decimal(5).sqrt())/2


def generate_master(directory, layout_zip=None):
    exe=compile_program(directory,"geometry",GEOMETRY_CPP)
    lim=time_cutoff(MASTER_R)
    subprocess.run([str(exe), str(int(lim*1_000_000)), "1000000", "1250000",
                    "230",str(directory)],check=True,timeout=90)
    size=(directory/"size.txt").read_text().split()
    times=raw(directory,"times.i32","<i4",2)
    if not decimal_key(*times[-1]) < lim < decimal_key(*map(int,size[-2:])):
        raise ArithmeticError("Master ball cutoff failed its shell bracket")
    keys=raw(directory,"site_keys.i32","<i4",6)
    phi=(1+math.sqrt(5))/2
    dx,dy=math.cos(2*math.pi/5),math.sin(2*math.pi/5)
    with (directory/"angle.f64").open("wb") as out, (directory/"order.f64").open("wb") as order_angles:
        for start in range(0,len(keys),32768):
            v=keys[start:start+32768]
            x=v[:,2]+phi*v[:,3]
            y=v[:,4]+phi*v[:,5]
            np.mod(np.arctan2(dy*y,x+dx*y),2*np.pi).astype("<f8",copy=False).tofile(out)
            # This arithmetic-only polar coordinate preserves circular order
            # under the oblique basis. It reproduces the delivered slot digest
            # without using libm atan2 to break construction ties.
            norm=np.abs(x)+np.abs(y)
            frac=np.divide(x,norm,out=np.zeros_like(x),where=norm!=0)
            key=np.where(y>=0,1-frac,3+frac)
            key[norm==0]=0
            key.astype("<f8",copy=False).tofile(order_angles)
    if layout_zip is None:
        order=compile_program(directory,"order",ORDER_CPP)
        subprocess.run([str(order)]+[str(directory/name) for name in
                       ("edges.i32","faces.i32","parity.u8","slots.i32","order.f64")],
                       check=True,timeout=90)
    else:
        slots=np.memmap(directory/"slots.i32",mode="w+",dtype="<i4",shape=(len(keys),))
        with ZipFile(layout_zip) as z, z.open("wires.csv") as f, io.TextIOWrapper(f) as inp:
            reader=csv.DictReader(inp)
            for vertex in range(len(slots)):
                row=next(reader)
                if int(row["vertex"])!=vertex:
                    raise ValueError("Unexpected archived vertex order")
                slots[vertex]=int(row["slot_um"])
            if next(reader,None) is not None:
                raise ValueError("Extra archived wire")
        slots.flush()
    slots=raw(directory,"slots.i32","<i4")
    if hashlib.sha256(slots).hexdigest()!=SLOT_SHA:
        raise ValueError("Physical slot hash differs from the published device. Use --layout-zip centre_out_R13p25.zip.")
    return dict(slots=slots, angle=raw(directory,"angle.f64","<f8"),
                parity=raw(directory,"parity.u8","u1"), shell=raw(directory,"shell.i32","<i4"),
                edges=raw(directory,"edges.i32","<i4",2), faces=raw(directory,"faces.i32","<i4",4),
                times=times)


def wire_maxima(g):
    # Derive both wire endpoints from actual occupied junctions.
    slots=g["slots"]; n=len(slots)
    first=np.full(n,n,dtype=np.int32)
    last=np.full(n,-1,dtype=np.int32)
    count=np.zeros(n,dtype=np.uint8)
    for start in range(0,len(g["edges"]),65536):
        u,v=g["edges"][start:start+65536].T
        for p,q in ((u,v),(v,u)):
            np.minimum.at(first,p,slots[q])
            np.maximum.at(last,p,slots[q])
            np.add.at(count,p,1)
    ans=[]
    length=last-first
    for p,name in enumerate(("row","column")):
        ids=np.flatnonzero(g["parity"]==p)
        maxlen=int(length[ids].max())
        matched=ids[length[ids]==maxlen]
        for v in matched:
            ans.append(dict(radius=MASTER_R,family=name,vertex_id=int(v),slot_um=int(slots[v]),
                            first_junction_um=int(first[v]),last_junction_um=int(last[v]),
                            length_um=maxlen,length_mm=maxlen/1000,junction_count=int(count[v]),
                            birth_shell=int(g["shell"][v]),family_max_ties=len(matched)))
    return ans


def ball_arrays(g,R):
    keys=g["times"]
    h2=math.sqrt(5)
    shell_radii=np.arccosh(1+2*(keys[:,0]+(1+h2)*.5*keys[:,1])/h2)
    j=int(np.searchsorted(shell_radii,R,side="right"))
    lim=time_cutoff(R)
    if j==0 or decimal_key(*keys[j-1])>lim or (j<len(keys) and decimal_key(*keys[j])<=lim):
        raise ValueError("Radius numerically ambiguous at a shell; use a nearby radius")
    n=int(np.searchsorted(g["shell"],j))
    # Whole-shell readout nearest 309/500 of the ball. A tie includes fewer sites.
    counts=np.r_[0,np.cumsum(np.bincount(g["shell"][:n],minlength=j))]
    inside_choices=counts[:-1]
    index=j-1-np.argmin(abs(500*inside_choices[::-1]-191*n))
    boundary=np.arange(counts[index],n,dtype=np.int32)
    edges=g["edges"]
    if n<len(g["shell"]):
        edges=edges[(edges[:,0]<n)&(edges[:,1]<n)]
    faces=g["faces"][:np.searchsorted(g["faces"][:,0],n)]
    if len(faces) and np.max(faces)>=n:
        raise ArithmeticError("Invalid face cutoff")
    return (n,edges,faces,boundary,shell_radii[g["shell"][:n]],int(index),j)


def rss_mib(who=resource.RUSAGE_SELF):
    return resource.getrusage(who).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)


def write_table(file, rows):
    with file.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def coulomb_phases(edges, faces, slots, row_mask, radius, rtol=3e-14):
    """1 nT signed, row-to-column, minimum-norm bond phases on this exact ball.

    edges must be lexicographically sorted (row vertex ID, column vertex ID);
    faces are cyclic, coherently oriented corner IDs. Both arrays must already
    be restricted to the geodesic ball, with slots inherited from the endpoint.
    Solve (4 I - dual_adjacency) u = signed rectangle areas in squared pitches.
    Each bond phase in these units is u[left] - u[right], with exterior u=0.
    Returns (float64 bond radians, diagnostics). No dense matrices are formed.
    """
    import math
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import cg

    edges, faces, slots = np.asarray(edges), np.asarray(faces), np.asarray(slots)
    row_mask = np.asarray(row_mask, dtype=bool)
    ne, nf = len(edges), len(faces)
    nv = len(slots)
    if edges.ndim != 2 or edges.shape[1] != 2 or faces.ndim != 2 or faces.shape[1] != 4:
        raise ValueError("Expected two endpoints per edge and four corners per face")
    if row_mask.shape != (nv,) or not np.issubdtype(slots.dtype, np.integer):
        raise ValueError("Expected one integer slot and one family per vertex")
    if ne > 2_000_000_000 or nv > 2_000_000_000:
        raise ValueError("Graph exceeds packed integer index range")
    pitch_m, field_T = 1e-6, 1e-9
    flux_quantum = 6.62607015e-34 / (2 * 1.602176634e-19)
    alpha = 2 * math.pi * field_T * pitch_m**2 / flux_quantum
    stats = dict(dual_iterations=0, dual_residual_bound_pitch2=0.0,
                 edge_phase_error_bound_rad=0.0, primal_divergence_integer=0,
                 max_abs_phase_rad=0.0, phase_quantum_rad=alpha)
    if nf == 0:
        if ne+1 != nv: raise ValueError("Face-free connected ball is not a tree")
        return np.zeros(ne), stats
    if ne - nv + 1 != nf: raise ValueError("Faces do not account for the cycle-space dimension")
    block = 32768
    def batches(n):
        for i in range(0, n, block):
            yield slice(i, min(i+block, n))

    # Match each face side to a unique geometric bond. Its sign is positive
    # precisely when face traversal follows the chosen row-to-column direction.
    packed = np.empty(ne, dtype=np.int64)
    for sl in batches(ne):
        r, c = edges[sl].T
        if np.any(~row_mask[r]) or np.any(row_mask[c]):
            raise ValueError("Expected edges oriented from row to column")
        packed[sl] = r.astype(np.int64)*nv + c
    if np.any(packed[1:] <= packed[:-1]):
        raise ValueError("Edge endpoints must be unique and lexicographically sorted")
    owners = np.full((2, ne), nf, dtype=np.int32)
    face_edges = np.empty((nf, 4), dtype=np.int32)
    area = np.zeros(nf, dtype=np.int64)
    for sl in batches(nf):
        q = np.arange(sl.start, sl.stop, dtype=np.int32)
        f = faces[sl]
        for side in range(4):
            a, b = f[:, side], f[:, (side+1)%4]
            pos = row_mask[a]
            if np.any(pos == row_mask[b]): raise ValueError("Non-bipartite face side")
            r, c = np.where(pos, a, b), np.where(pos, b, a)
            key = r.astype(np.int64)*nv + c
            ix = np.searchsorted(packed, key)
            if np.any(ix == ne) or np.any(packed[ix] != key):
                raise ValueError("A face side is missing in the graph")
            sign_index = (~pos).astype(np.intp)
            if np.any(owners[sign_index,ix] != nf):
                raise ValueError("Two faces claim the same oriented side")
            owners[sign_index,ix] = q
            face_edges[sl,side] = ix
            geom = slots[r].astype(np.int64)*slots[c]
            area[sl] += np.where(pos, geom, -geom)
    del packed
    if np.count_nonzero(owners != nf) != 4*nf:
        raise ValueError("Duplicate oriented face sides")
    common = (owners[0] < nf) & (owners[1] < nf)
    left, right = owners[0,common], owners[1,common]
    ids = np.arange(nf, dtype=np.int32)
    rr, cc = np.r_[ids,left,right], np.r_[ids,right,left]
    val = np.full(len(rr), -1.0)
    val[:nf] = 4
    A = csr_matrix((val, (rr, cc)), shape=(nf, nf))
    del val, rr, cc, left, right, ids, common
    steps = 0
    def advance(_):
        nonlocal steps
        steps += 1
    try:
        u, info = cg(A, area.astype(float), rtol=rtol, atol=0, maxiter=300, callback=advance)
    except TypeError:
        u, info = cg(A, area.astype(float), tol=rtol, atol=0, maxiter=300, callback=advance)
    if info or not np.all(np.isfinite(u)):
        raise ArithmeticError(f"Dual Coulomb solve failed to converge: {info}")
    del A

    # Turn this floating-point proposal into an explicitly checked rational
    # potential. With the guards below, every residual and divergence sum
    # fits in signed int64; all integers converted to float fit in 53 bits.
    scale = 1 << 28
    if np.max(np.abs(u))*scale >= 2**48 or int(np.max(np.abs(area)))*scale >= 2**59:
        raise OverflowError("Insufficient fixed-point range for the submitted dual solution")
    Q = np.empty(nf+1, dtype=np.int64)
    Q[:-1] = np.rint(u*scale).astype(np.int64)
    Q[-1] = 0
    del u
    bond_q = Q[owners[0]]-Q[owners[1]]
    del Q, owners
    max_residual = 0
    for sl in batches(nf):
        f = faces[sl]
        circulation = np.sum(np.where(row_mask[f], 1, -1)*bond_q[face_edges[sl]], axis=1)
        max_residual = max(max_residual, int(np.abs(scale*area[sl] - circulation).max()))
    del face_edges, area
    div = np.zeros(nv, dtype=np.int64)
    for sl in batches(ne):
        r, c = edges[sl].T
        np.add.at(div, r, bond_q[sl])
        np.add.at(div, c, -bond_q[sl])
    if np.any(div): raise ArithmeticError("Nonzero exact primal divergence")
    phase = bond_q.astype(float) * (alpha / scale)
    abs_phase = float(np.max(np.abs(phase)))
    # On the square-center dual, log(cosh(rho)) has mean drift >= log(phi)/2
    # > .24 per unbiased step: multiply the 4 opposite-direction step factors
    # in pairs to bound their product below by cosh(s)^2 = phi^2. Before
    # exit centers are at rho <= R, and the exit step has length s < 1.07.
    # Stopping the drift gives sup E[tau] <= (ceil(R)+1.07)/.24. The killed
    # walk Green formula bounds ||A^-1||_infty by sup E[tau]/4. An edge
    # difference costs at most two face errors. 3.04e-6 > alpha in exact SI.
    error_bound = ((math.ceil(radius)+1.071)/0.239 * 0.5 * (max_residual/scale)
                   * 3.04e-6 + 1e-14*max(1.0, abs_phase))
    stats.update(dual_iterations=steps, dual_residual_bound_pitch2=max_residual/scale,
                 edge_phase_error_bound_rad=error_bound, max_abs_phase_rad=abs_phase)
    return phase, stats


import numpy as np


def witten_reference(mu):
    """Zero-field standard branch of the {4,5} fourth-order mass relation."""
    h2 = (np.sqrt(5.0) - 1.0) / 4.0
    y = np.asarray(mu, dtype=float) / (5.0 * h2)
    if np.any(y < 0) or not np.all(np.isfinite(y)):
        raise ValueError("This scan assumes finite nonnegative physical mass m²/J.")
    b = 1.0 + h2 / 2.0
    # Rationalized root of y=(h²/4)X²+(1+h²/2)X, X=Delta(Delta-1).
    x = 2.0 * y / (b + np.sqrt(b*b + h2*y))
    return (1.0 + np.sqrt(1.0 + 4.0*x)) / 2.0


def plan_witten_sample(boundary_ids, angles, n_sources=32, n_targets=0, seed=20261206):
    """Choose one random source in each equal-population angular-rank stratum.

    Sources have distinct IDs. The target sample (if requested) is simple
    random without replacement, independent of the sources and shared across
    all sources, masses and both fields. Zero requests all boundary targets.
    """
    ids = np.asarray(boundary_ids, dtype=np.int64)
    if len(ids) < 2 or n_sources < 2 or n_targets < 0 or n_targets == 1:
        raise ValueError("At least two boundary, source and target sites are needed.")
    n_sources = min(n_sources, len(ids))
    ordered = ids[np.lexsort((ids, np.mod(angles[ids], 2*np.pi)))]
    rng = np.random.default_rng(seed)
    edges = np.arange(n_sources+1, dtype=np.int64) * len(ids) // n_sources
    sources = ordered[rng.integers(edges[:-1], edges[1:])]
    if not n_targets or n_targets >= len(ids):
        targets = ids
    else:
        targets = np.sort(rng.choice(ids, size=n_targets, replace=False))
    return sources, targets


def witten_x(source, nonself_targets, angles, rho):
    """x=log(chi²/(epsilon_s epsilon_t)), epsilon=2 exp(-rho)."""
    dt = angles[nonself_targets] - angles[source]
    chord = 2 * np.abs(np.sin(dt * 0.5))
    if np.any(chord <= 1e-12):
        raise ValueError("Distinct boundary sites share an angular ray; the radial fit is undefined.")
    return 2*np.log(chord) + rho[source] + rho[nonself_targets] - np.log(4.0)


def witten_source_stats(source, targets, angles, rho, column, chunk_size=65536):
    """One source's sufficient statistics; the diagonal is always excluded."""
    sums = np.zeros(6)
    for begin in range(0, len(targets), chunk_size):
        t = targets[begin:begin+chunk_size]
        t = t[t != source]
        if not len(t):
            continue
        x = witten_x(source, t, angles, rho)
        g = column[t]
        if not np.all(np.isfinite(g)) or np.any(g <= 0):
            raise ArithmeticError("A fitted covariance is nonfinite or nonpositive.")
        y = np.log(g)
        sums += (len(t), x.sum(), y.sum(), x @ x, x @ y, y @ y)
    return sums


def witten_audit_targets(source, targets, seed, count=128):
    """A fixed uniform raw-pair subsample for inspection, separate from the OLS."""
    if count < 0:
        raise ValueError("Audit sample size cannot be negative.")
    valid = targets[targets != source]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(source), 739]))
    return np.sort(rng.choice(valid, size=min(len(valid), count), replace=False))


def _witten_fit_totals(totals):
    n, sx, sy, sxx, sxy, syy = np.asarray(totals, dtype=np.longdouble).T
    xx = sxx - sx*sx/n
    xy = sxy - sx*sy/n
    yy = syy - sy*sy/n
    if np.any(xx <= 0) or np.any(yy <= 0):
        raise ArithmeticError("The requested regression has no predictor or response variation.")
    delta = -xy/xx
    intercept = (sy+delta*sx)/n
    sse = np.maximum(0., yy - xy*xy/xx)
    return delta, intercept, 1 - sse/yy, np.sqrt(sse/n)


def _witten_jackknife(replicas):
    r = np.asarray(replicas, dtype=np.longdouble)
    return float(np.sqrt((len(r)-1)/len(r)*np.sum((r-r.mean())**2)))


def fit_witten(stats):
    """Pooled regression and source-location sensitivity (delete one source)."""
    stats = np.asarray(stats, dtype=np.longdouble)
    if stats.ndim != 2 or stats.shape[1] != 6 or len(stats) < 2:
        raise ValueError("Provide at least two source rows with six sufficient statistics.")
    total = stats.sum(axis=0)
    d, c, r2, rms = _witten_fit_totals(total)
    loo = _witten_fit_totals(total[None, :] - stats)[0]
    return dict(delta=float(d), intercept=float(c), r_squared=float(r2),
                rms_log_residual=float(rms), n_pairs=int(total[0]), n_sources=len(stats),
                jackknife_se=_witten_jackknife(loo)), np.asarray(loo, dtype=float)


def paired_witten_shift(stats0, stats1):
    """Source-jackknife uncertainty on Delta(1 nT)-Delta(0), paired by source ID."""
    a, b = np.asarray(stats0), np.asarray(stats1)
    if a.shape != b.shape or not np.array_equal(a[:, [0, 1, 3]], b[:, [0, 1, 3]]):
        raise ValueError("The field comparison needs identical source-target geometries.")
    fit0, loo0 = fit_witten(a)
    fit1, loo1 = fit_witten(b)
    return dict(delta_shift=fit1["delta"]-fit0["delta"],
                paired_jackknife_se=_witten_jackknife(loo1-loo0))


# Symmetric sparse LDL^T of a weighted, pinned graph. Only negative
# off-diagonals occur, so both triangular solves add nonnegative quantities
# for a nonnegative source. Also usable for a general signed right-hand side.
_GREEN_CPP = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using I=int32_t;
using D=double;
namespace {
struct System {
    I n, m; size_t cap;
    std::vector<I> perm, ap, ai, eid, parent, mark, used, lp, li, pattern, trail;
    std::vector<D> lx, piv, y;
    bool factored=false;
    double min_pivot=0;
    System(I count, I edges, const I* ends, const D* theta, size_t limit):
            n(count),m(edges),cap(limit) {
        if (n < 1 || n > 2500000 || m < 0 || int64_t(m)>int64_t(5)*n)
            throw std::runtime_error("out-of-range graph size");
        // Includes all fixed local arrays, the upper triangle keyed to the
        // input bond list, and transient ordering/symbolic storage.
        if (fixed_bytes()>cap) throw std::runtime_error("fixed sparse solver arrays exceed memory limit");
        // Binary angular sectors with about 12 sites per finest sector.
        // Assign one endpoint of every sector-crossing bond to its LCA
        // separator. Both children are eliminated before their separator.
        I L=1;
        while (int64_t(L)*12 < n) L*=2;
        perm.resize(n);
        ap.assign(n+1,0);
        {
            std::vector<I> leaf(n),node(n),start(2*L+1,0);
            const D tau=2*std::acos(-1.);
            for (I i=0;i<n;i++) {
                if (!std::isfinite(theta[i])) throw std::runtime_error("nonfinite angle");
                D fraction=theta[i]/tau;
                fraction-=std::floor(fraction);
                node[i]=leaf[i]=L+std::min<I>(L-1,static_cast<I>(fraction*L));
            }
            for (I e=0;e<m;e++) {
                I u=ends[2*e],v=ends[2*e+1];
                if(u<0||v<0||u>=n||v>=n||u==v) throw std::runtime_error("invalid bond");
                if(leaf[u]==leaf[v]) continue;
                if(leaf[u]>leaf[v]) std::swap(u,v);
                I a=leaf[u],b=leaf[v];
                while (a!=b) {a/=2;b/=2;}
                node[u]=std::min(node[u],a);  // both nodes are ancestors on this path
            }
            for(I h:node) ++start[h];
            I next=0;
            auto post=[&](auto&& self,I h)->void{
                if (h<L) {self(self,h*2); self(self,h*2+1);}
                I cnt=start[h]; start[h]=next; next+=cnt;
            };
            post(post,1);
            for(I i=n;i--;) perm[i]=start[node[i]]++;
        }
        // Compressed upper-triangular adjacency. Column k stores i<k.
        for(I e=0;e<m;e++) ++ap[std::max(perm[ends[2*e]],perm[ends[2*e+1]])+1];
        std::partial_sum(ap.begin(),ap.end(),ap.begin());
        ai.resize(m); eid.resize(m);
        {
            auto next=ap;
            for(I e=0;e<m;e++) {
                I a=perm[ends[2*e]],b=perm[ends[2*e+1]];
                if (a>b) std::swap(a,b);
                I where=next[b]++; ai[where]=a; eid[where]=e;
            }
        }
        parent.assign(n,-1);mark.assign(n,-1);used.assign(n,0);lp.assign(n+1,0);
        // The reach of the upper-triangle entries in the elimination tree
        // gives exactly the nonzeros required in each Cholesky column.
        int64_t total=0;
        for(I k=0;k<n;k++){
            mark[k]=k;
            for(I p=ap[k];p<ap[k+1];p++) {
                I i=ai[p];
                while(mark[i]!=k) {
                    if(parent[i]<0) parent[i]=k;
                    ++used[i]; ++total;
                    if (total>std::numeric_limits<I>::max() ||
                        fixed_bytes()+uint64_t(total)*12>cap)
                        throw std::runtime_error("symbolic LDL fill exceeds memory cap");
                    mark[i]=k; i=parent[i];
                }
            }
        }
        for(I i=0;i<n;i++) lp[i+1]=lp[i]+used[i];
        li.resize(total);lx.resize(total);piv.resize(n);y.resize(n);
        pattern.resize(n);trail.resize(n);
    }
    uint64_t fixed_bytes() const {
        return 72*uint64_t(n)+8*uint64_t(m)+4096;
    }
    void factor(const D* weights,const D* pin,D mu) {
        factored=false;
        if(!std::isfinite(mu)||mu<0) throw std::runtime_error("invalid mass");
        for(I i=0;i<n;i++) {
            if (!std::isfinite(pin[i]) || pin[i]<0) throw std::runtime_error("invalid pin");
            piv[perm[i]]=mu+pin[i];
        }
        for (I k=0;k<n;k++) {
            for(I p=ap[k];p<ap[k+1];p++) {
                D w=weights[eid[p]];
                if(!(w>0) || !std::isfinite(w)) throw std::runtime_error("nonpositive or invalid bond stiffness");
                piv[k]+=w;piv[ai[p]]+=w;
            }
        }
        std::fill(y.begin(),y.end(),0.);
        std::fill(mark.begin(),mark.end(),-1);
        std::fill(used.begin(),used.end(),0);
        min_pivot=std::numeric_limits<D>::infinity();
        for(I k=0;k<n;k++) {
            I top=n;
            mark[k]=k;
            for(I p=ap[k];p<ap[k+1];p++) {
                I i=ai[p];
                y[i]-=weights[eid[p]];
                I len=0;
                while(mark[i]!=k) {trail[len++]=i;mark[i]=k;i=parent[i];}
                while(len>0) pattern[--top]=trail[--len];
            }
            for(;top<n;top++) {
                I i=pattern[top];
                D yi=y[i]; y[i]=0;
                I end=lp[i]+used[i];
                for(I p=lp[i];p<end;p++) y[li[p]]-=lx[p]*yi;
                D l=yi/piv[i];
                if(l>0 || end>=lp[i+1]) throw std::runtime_error("checked LDL structure/sign failed");
                piv[k]-=l*yi; li[end]=k; lx[end]=l; ++used[i];
            }
            if(!(piv[k]>0) || !std::isfinite(piv[k])) throw std::runtime_error("nonpositive LDL pivot");
            min_pivot=std::min(min_pivot,piv[k]);
        }
        factored=true;
    }
    void solve(I source,const D* rhs,D* answer) {
        if(!factored) throw std::runtime_error("factor the current matrix before solving");
        if(source<0) {for(I i=0;i<n;i++) y[perm[i]]=rhs[i];}
        else {
            if(source>=n) throw std::runtime_error("invalid source index");
            std::fill(y.begin(),y.end(),0.); y[perm[source]]=1.;
        }
        // L z = b, D v = z, L^T x = v. For a unit source all products
        // subtracted below are nonpositive, including for tiny distant x.
        for(I i=0;i<n;i++) {
            D z=y[i]; if(z==0) continue;
            for(I p=lp[i];p<lp[i+1];p++) y[li[p]]-=lx[p]*z;
        }
        for(I i=0;i<n;i++) y[i]/=piv[i];
        for(I i=n;i--;) {
            D z=y[i];
            for(I p=lp[i];p<lp[i+1];p++) z-=lx[p]*y[li[p]];
            y[i]=z;
        }
        for(I i=0;i<n;i++) answer[i]=y[perm[i]];
    }
};
thread_local std::string last_err;
}
extern "C" {
const char* green_error(){return last_err.c_str();}
void* green_create(I n,I m,const I* uv,const D* theta,int cap) {
    try{return new System(n,m,uv,theta,size_t(cap)*1024*1024);}
    catch(const std::exception&e){last_err=e.what();return nullptr;}
}
int green_factor(System*s,const D*w,const D*pin,D mu) {
    try{s->factor(w,pin,mu);return 0;}catch(const std::exception&e){last_err=e.what();return 1;}
}
int green_solve(System*s,I source,const D*rhs,D*answer) {
    try{s->solve(source,rhs,answer);return 0;}catch(const std::exception&e){last_err=e.what();return 1;}
}
int64_t green_nnz(System*s){return int64_t(s->li.size())+s->n;}
double green_pivot(System*s){return s->min_pivot;}
void green_destroy(System*s){delete s;}
}
"""
_GREEN_BINDING = None
_GREEN_TMP = None


def _green_lib(work_dir=None):
    import ctypes as ct
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    global _GREEN_BINDING, _GREEN_TMP
    if _GREEN_BINDING is not None:
        return _GREEN_BINDING
    _GREEN_TMP = tempfile.TemporaryDirectory(prefix="green45-",
                                              dir=None if work_dir is None else str(work_dir))
    d = Path(_GREEN_TMP.name)
    cpp = d / "solver.cpp"
    cpp.write_text(_GREEN_CPP)
    libpath = d / ("green.dylib" if sys.platform == "darwin" else "green.so")
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fPIC", flag,
                    str(cpp), "-o", str(libpath)], check=True, timeout=90)
    lib = ct.CDLL(str(libpath))
    ptr = ct.c_void_p
    signatures = {
        "green_error": (ct.c_char_p, []),
        "green_create": (ptr, [ct.c_int, ct.c_int, ptr, ptr, ct.c_int]),
        "green_factor": (ct.c_int, [ptr, ptr, ptr, ct.c_double]),
        "green_solve": (ct.c_int, [ptr, ct.c_int, ptr, ptr]),
        "green_nnz": (ct.c_int64, [ptr]),
        "green_pivot": (ct.c_double, [ptr]),
        "green_destroy": (None, [ptr])}
    for name, (restype, argtypes) in signatures.items():
        fun = getattr(lib, name)
        fun.argtypes = argtypes
        fun.restype = restype
    _GREEN_BINDING = lib
    return lib


class GreenSolver:
    """Nested-dissection positive sparse LDL^T. column(i) returns (K^-1)[:,i]."""
    def __init__(self, edges, theta, work_dir=None, factor_mib=220):
        import numpy as np
        if not 1 <= factor_mib <= 1024:
            raise ValueError("factor_mib must be within 1..1024")
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        edge = np.ascontiguousarray(edges, dtype=np.int32)
        if theta.ndim != 1 or edge.ndim != 2 or edge.shape[1] != 2:
            raise ValueError("Expected theta[N] and edges[E,2]")
        self.n, self.m = len(theta), len(edge)
        self.lib = _green_lib(work_dir)
        self.ptr = self.lib.green_create(self.n, self.m, edge.ctypes.data,
                                         theta.ctypes.data, factor_mib)
        if not self.ptr:
            raise RuntimeError(self.lib.green_error().decode())
        self.nnz = self.lib.green_nnz(self.ptr)

    def factor(self, weights, pin, mu):
        import numpy as np
        w = np.ascontiguousarray(weights, dtype=np.float64)
        p = np.ascontiguousarray(pin, dtype=np.float64)
        if w.shape != (self.m,) or p.shape != (self.n,):
            raise ValueError("Unexpected weight or pin shape")
        if self.lib.green_factor(self.ptr, w.ctypes.data, p.ctypes.data, float(mu)):
            raise RuntimeError(self.lib.green_error().decode())
        self.min_pivot = self.lib.green_pivot(self.ptr)
        return self

    def column(self, source):
        import numpy as np
        if not 0 <= source < self.n:
            raise ValueError("Source index is out of bounds")
        answer = np.empty(self.n, dtype=np.float64)
        if self.lib.green_solve(self.ptr, int(source), None, answer.ctypes.data):
            raise RuntimeError(self.lib.green_error().decode())
        return answer

    def solve(self, rhs):
        import numpy as np
        b = np.ascontiguousarray(rhs, dtype=np.float64)
        if b.shape != (self.n,):
            raise ValueError("Unexpected right-hand-side shape")
        answer = np.empty(self.n, dtype=np.float64)
        if self.lib.green_solve(self.ptr, -1, b.ctypes.data, answer.ctypes.data):
            raise RuntimeError(self.lib.green_error().decode())
        return answer

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.green_destroy(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()


def dense_witten_check(edges, slots, row_mask, phase, pin, mu, field, sources, columns):
    """Independent small-ball audit. Inputs use radians/nT and unscaled K^-1 columns."""
    import numpy as np
    p = np.asarray(pin, dtype=float)
    n = len(p)
    if n > 128:
        raise ValueError("Dense verification is restricted to 128 vertices")
    ed = np.asarray(edges, dtype=np.int32)
    slots = np.asarray(slots, dtype=float)
    row = np.asarray(row_mask, dtype=bool)
    phase = np.asarray(phase, dtype=float)
    src = np.atleast_1d(np.asarray(sources, dtype=int))
    if src.size == 0 or ed.shape != (len(phase), 2):
        raise ValueError("Invalid source list or edge phases")
    u, v = ed.T
    if np.any(row[u] == row[v]):
        raise ValueError("Wires on a junction must belong to different families")
    # Use the input edge direction. The Coulomb projection is unique after
    # vertex gradients have been removed, including either global orientation.
    r = np.where(row[u], u, v)
    c = np.where(row[u], v, u)
    D = np.zeros((len(ed),n))
    D[np.arange(len(ed)),u] = 1
    D[np.arange(len(ed)),v] = -1
    quantum = 6.62607015e-34 / (2 * 1.602176634e-19)
    alpha = 2*np.pi*1e-21/quantum
    if len(ed):
        raw = (alpha * np.where(row[u],1.,-1.) * (slots[r]-slots[r[0]]) *
               (slots[c]-slots[c[0]]))
        # Solve directly on bonds by QR/SVD, independently of planar face sums.
        gradient = D[:,1:]
        expected_phase = raw - gradient @ np.linalg.lstsq(gradient,raw,rcond=None)[0]
    else:
        expected_phase = np.empty(0)
    norm_inf = lambda a: float(np.max(np.abs(a), initial=0.))
    plus = norm_inf(expected_phase-phase)
    minus = norm_inf(expected_phase+phase)
    phase_error = min(plus,minus)
    if phase_error > 1e-6:
        raise ArithmeticError(f"Independent primal/dual phases disagree by {phase_error:g} rad")
    w = np.cos(float(field)*expected_phase)
    K = (D.T * w) @ D + np.diag(p+float(mu))
    dense = np.linalg.solve(K,np.eye(n))[:,src]
    if isinstance(columns,np.ndarray):
        observed = np.asarray(columns,dtype=float)
        if observed.ndim == 1:
            observed = observed[:,None]
        if observed.shape != dense.shape and observed.T.shape == dense.shape:
            observed = observed.T
    else:
        observed = np.column_stack(list(columns))
    if observed.shape != dense.shape or np.any(dense<=0) or np.any(observed<=0):
        raise ValueError("Dense audit needs positive unscaled Green columns")
    absolute = norm_inf(dense-observed)
    relative = norm_inf((dense-observed)/dense)
    if relative > 2e-7:
        raise ArithmeticError(f"Dense independent covariance check differs by {relative:g} relative")
    return dict(sites=n,sources=src.size,phase_primal_dual_max_abs_rad=phase_error,
                phase_orientation_sign=(1 if plus<=minus else -1),
                covariance_max_abs=absolute,covariance_max_relative=relative,
                direct_retained_min=float(dense.min()))


def walk_witten_check(edges, weights, pin, mu, source, column):
    """Audit one complete column via a positive path sum with only sparse multiplies.

    With K=D-W, x_t = sum_{j=0}^{t-1} (D^-1 W)^j D^-1 e_s.
    In exact arithmetic each term is nonnegative. If q bounds ||D^-1 W||_inf
    below 1, the omitted tail is <= q^t/(D_ss*(1-q)) in absolute sup norm.
    """
    import math
    import numpy as np
    from scipy.sparse import coo_matrix
    edge = np.asarray(edges,dtype=np.int32)
    wt = np.asarray(weights,dtype=np.float64)
    p = np.asarray(pin,dtype=np.float64)
    reference = np.asarray(column,dtype=np.float64)
    n = len(reference)
    if (np.any(~np.isfinite(reference)) or np.any(reference<=0) or
            np.any(~np.isfinite(wt)) or np.any(wt<=0) or np.any(wt>1+1e-15)):
        raise ValueError("Walk-sum check expects positive Green entries and physical cosines")
    if p.shape!=(n,) or edge.shape!=(len(wt),2) or not 0<=source<n:
        raise ValueError("Incorrect path-sum input shape")
    u,v = edge.T
    rows, cols = np.concatenate((u,v)),np.concatenate((v,u))
    W = coo_matrix((np.tile(wt,2),(rows,cols)),shape=(n,n)).tocsr()
    del rows,cols
    row_weight=np.asarray(W.sum(axis=1)).ravel()
    diagonal = np.asarray(p+float(mu)+row_weight)
    if np.any(diagonal<=0):
        raise ValueError("Invalid graph diagonal")
    q_observed = float(np.max(row_weight/diagonal))
    # Analytic bound for the graph in this problem: degree<=5, each w<=1,
    # and p>=0. Use the upward adjacent float, capped at 1.
    if float(mu)>0 and np.min(p)>=0 and np.max(row_weight)<=5+1e-12:
        q = min(1., float(np.nextafter(5./(5.+float(mu)),float("inf"))))
    else:
        q = min(1., float(np.nextafter(q_observed,float("inf"))))
    minref=float(reference.min())
    if q==0:
        terms=1
    elif q < 1:
        # At least 240 for a check at the standard mass mu=2.25; give smaller
        # positive masses additional steps when needed, up to the CPU guard.
        requested=math.ceil(math.log(1e-10*minref*diagonal[source]*(1-q))/math.log(q))
        terms=min(600,max(240,requested))
    else:
        terms=600
    x = np.zeros(n)
    inv_diagonal=1/diagonal
    for _ in range(terms):
        wx = W @ x
        wx[source] += 1.
        np.multiply(wx, inv_diagonal, out=x)
    diff=np.abs(x-reference)
    relative_vector = diff/reference
    maxrel=float(relative_vector.max())
    tail=(q**terms/(diagonal[source]*(1-q))) if q<1 else None
    # Finite truncation cannot explain an error larger than tail/min(reference)
    # in exact arithmetic. Also allow normal double precision roundoff.
    if (tail is not None and tail/minref < 1e-7 and maxrel > 1e-7):
        raise ArithmeticError(f"Independent path sum disagrees by {maxrel:g} relative")
    i=int(np.argmin(reference))
    return dict(vertices=n,source=int(source),mass=float(mu),terms=terms,
                measured_row_sum_contraction=q_observed,contraction_upper=q,
                exact_arithmetic_abs_tail_upper=None if tail is None else float(tail),
                exact_arithmetic_relative_tail_upper_vs_reference=(None if tail is None else float(tail/minref)),
                max_abs_error=float(diff.max()),max_relative_error=maxrel,
                worst_relative_site=int(relative_vector.argmax()),
                least_green_site=i,least_green_sparse_ldl=float(reference[i]),
                least_green_walk_sum=float(x[i]))


def plot_results(output_dir):
    """Make the two figures from results.csv, with no access to solve state."""
    import csv
    import math
    import os
    from pathlib import Path
    import tempfile

    import numpy as np

    folder = Path(output_dir)
    with (folder / "results.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = ("R", "mu", "delta0", "delta1", "se0", "se1", "shift",
                    "paired_se", "reference")
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError("The Witten results table is missing a required plotting column.")
        data = [{key: float(row[key]) for key in required} for row in reader]
    if not data:
        raise ValueError("No Witten fit rows to plot.")
    if len({(r["R"], r["mu"]) for r in data}) != len(data):
        raise ValueError("More than one Witten fit row for the same radius and mass.")
    # Temp cache also works when the user has a read-only home directory.
    with tempfile.TemporaryDirectory(prefix="witten45-mpl-") as cache:
        old_cache = os.environ.get("MPLCONFIGDIR")
        if not old_cache:
            os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib import pyplot as plt
            from matplotlib.lines import Line2D

            radii = sorted({r["R"] for r in data})
            masses = sorted({r["mu"] for r in data})
            blue, red, gray = "#0072B2", "#BD4D19", "#555960"
            palette = ("#0072B2", "#247859", "#9B4F86", "#B34727", "#6363A5", "#946819")
            style = {"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#80868C", "axes.linewidth": .7,
                     "axes.labelcolor": "#22282C", "xtick.color": "#41484F",
                     "ytick.color": "#41484F", "axes.titlelocation": "left",
                     "axes.titleweight": "semibold", "axes.titlesize": 11,
                     "savefig.facecolor": "white"}
            with plt.rc_context(style):
                cols = min(4, len(radii))
                rows = math.ceil(len(radii) / cols)
                fig, grid = plt.subplots(rows, cols, figsize=(max(5.4, 3.25*cols), 2.45*rows+1.7),
                                         squeeze=False, sharex=True, sharey=True)
                fig.subplots_adjust(left=.073 if cols > 1 else .15, right=.983,
                                    top=1-.98/fig.get_figheight(), bottom=.63/fig.get_figheight(),
                                    wspace=.16, hspace=.35)
                fig.text(.035, .98, "Boundary scaling dimension across radii",
                         va="top", fontsize=16, fontweight="semibold", color="#1E2831")
                legend = [Line2D([], [], color=gray, lw=1.6, label="Lattice-corrected Witten"),
                          Line2D([], [], marker="o", ls="none", color=blue, mfc="none",
                                 mew=1.4, markersize=7, label="0 nT"),
                          Line2D([], [], marker="D", ls="none", color=red, mfc=red,
                                 markersize=3.4, label="1 nT")]
                fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.028, 1-.35/fig.get_figheight()),
                           ncol=3, frameon=False, columnspacing=1.7, handlelength=1.5)
                mmax = max(4.0, max(masses))
                fine = np.linspace(0., mmax, 300)
                ref = witten_reference(fine)
                for axis, radius in zip(grid.flat, radii):
                    values = sorted((r for r in data if r["R"] == radius), key=lambda r: r["mu"])
                    mass = [r["mu"] for r in values]
                    axis.plot(fine, ref, color=gray, lw=1.25, zorder=1)
                    axis.errorbar(mass, [r["delta0"] for r in values], [r["se0"] for r in values],
                                  fmt="o", ms=7, mfc="none", mew=1.35, color=blue,
                                  elinewidth=1.05, capsize=3.4, zorder=2)
                    axis.errorbar(mass, [r["delta1"] for r in values], [r["se1"] for r in values],
                                  fmt="D", ms=3.2, mfc=red, color=red, elinewidth=.8,
                                  capsize=1.8, zorder=3)
                    axis.set_title(f"R = {radius:g}", pad=6)
                    axis.grid(axis="y", alpha=.18, linewidth=.65)
                    axis.set_xlim(-.045*mmax, mmax*1.035)
                    if mmax == 4.:
                        axis.set_xticks([0, 1, 2, 3, 4])
                for axis in list(grid.flat)[len(radii):]:
                    axis.set_visible(False)
                fig.supxlabel(r"Bare mass $m^2/J$", y=.27/fig.get_figheight(), fontsize=11)
                fig.supylabel(r"Scaling dimension $\Delta$", x=.012, fontsize=11)
                fig.text(.99, .01, "Bars show delete-one-source standard errors.", ha="right",
                         va="bottom", fontsize=8.3, color="#525C65")
                fig.savefig(folder/"witten_vs_mass.png", dpi=180)
                plt.close(fig)

                cols = min(3, len(masses))
                rows = math.ceil(len(masses)/cols)
                fig, grid = plt.subplots(rows, cols, figsize=(max(5.4, 3.52*cols), 2.48*rows+1.6),
                                         squeeze=False, sharex=True, sharey=True)
                fig.subplots_adjust(left=.11 if cols > 1 else .18, right=.98,
                                    top=1-.83/fig.get_figheight(), bottom=.68/fig.get_figheight(),
                                    wspace=.17, hspace=.35)
                fig.text(.035, .98, "Field-induced change in the fitted dimension",
                         va="top", fontsize=16, fontweight="semibold", color="#1E2831")
                fig.text(.035, 1-.39/fig.get_figheight(),
                         "Both fields use the same source and target vertices at each radius.",
                         fontsize=10, color="#48525A", va="center")
                nonzero = np.array([abs(r["shift"]) for r in data if abs(r["shift"]) > 1e-13])
                symlog = bool(len(nonzero) and nonzero.max()/nonzero.min() > 2000)
                if symlog:
                    # Preserve sign and zero while exposing the inner radii.
                    threshold = 10.0**math.floor(math.log10(nonzero.max()/1000))
                    grid[0, 0].set_yscale("symlog", linthresh=threshold, linscale=.7)
                for i, (axis, mu) in enumerate(zip(grid.flat, masses)):
                    values = sorted((r for r in data if r["mu"] == mu), key=lambda r: r["R"])
                    c = palette[i % len(palette)]
                    axis.axhline(0, color="#80868C", ls="--", lw=.8, zorder=1)
                    axis.errorbar([r["R"] for r in values], [r["shift"] for r in values],
                                  [r["paired_se"] for r in values], color=c, fmt="o-", ms=4,
                                  lw=1.2, elinewidth=1, capsize=2.5, zorder=2)
                    axis.set_title(rf"$m^2/J = {mu:g}$", pad=7)
                    axis.grid(axis="y", alpha=.17, linewidth=.65)
                    if len(radii) <= 5:
                        axis.set_xticks(radii)
                for axis in list(grid.flat)[len(masses):]:
                    axis.set_visible(False)
                fig.supxlabel("Hyperbolic radius R", y=.25/fig.get_figheight(), fontsize=11)
                fig.supylabel(r"$\Delta(1\,\mathrm{nT})-\Delta(0)$", x=.009, fontsize=11)
                note = "Bars show paired delete-one-source standard errors."
                if symlog:
                    note += f"  The vertical scale is linear within ±{threshold:g} and logarithmic outside."
                fig.text(.99, .01, note, ha="right", va="bottom", fontsize=8.3, color="#525C65")
                fig.savefig(folder/"magnetic_shift.png", dpi=180)
                plt.close(fig)
        finally:
            if not old_cache:
                os.environ.pop("MPLCONFIGDIR", None)


GEOMETRY_CPP = r"""
// Exact radial construction from geometry.py with compact in-memory indexing.
// Compile using c++ -O2 -std=c++17 and invoke via compact_geometry.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace fs = std::filesystem;
using i32 = int32_t;
using i64 = int64_t;
using wide = __int128;
using Key = std::array<i32, 6>;
using Pair = std::array<i32, 2>;
using Frame = std::array<Key, 5>;

static i32 checked(i64 x) {
    if (x < INT32_MIN || x > INT32_MAX) throw std::overflow_error("Z[phi] key overflow");
    return static_cast<i32>(x);
}

// With a denominator <=10^6 and keys at most INT32_MAX both products fit
// the signed 128-bit range, including at the largest accepted CLI numerator.
static int sign(i64 a, i64 b) {
    wide u = 2 * wide(a) + b;
    if (u >= 0 && b >= 0) return u || b ? 1 : 0;
    if (u <= 0 && b <= 0) return -1;
    wide delta = u*u - 5*wide(b)*b;
    return (delta > 0 ? 1 : -1) * (u > 0 ? 1 : -1);
}

static int compare_time(const Key& u, const Key& v) {
    return sign(i64(u[0])-v[0], i64(u[1])-v[1]);
}

static void check_memory(long limit) {
    rusage data;
    if (getrusage(RUSAGE_SELF, &data)) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    const long scale = 1024*1024;
#else
    const long scale = 1024;
#endif
    if (data.ru_maxrss >= limit*scale) throw std::runtime_error("geometry RSS cap reached");
}

// Table slots hold only indices. The uniquely stored full key resolves every
// hash collision. Memory is linear in the configured vertex cap.
struct Node {
    Key key;
    Pair parents{{-1,-1}};
    bool parity = false;
    bool first_smaller = false;
};

class Geometry {
    std::vector<Node> nodes;
    std::vector<i32> hash_table;
    i32 cap;
    long rss;
    i64 numerator, denominator;
    bool have_next = false;
    Key next{};

    size_t position(const Key& key) const {
        uint64_t h = 1469598103934665603ULL;
        for (i32 x: key) {
            h ^= static_cast<uint32_t>(x);
            h *= 1099511628211ULL;
        }
        h ^= h >> 31;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        size_t mask = hash_table.size()-1;
        size_t index = h & mask;
        while (hash_table[index] != -1 && nodes[hash_table[index]].key != key)
            index = (index + 1) & mask;
        return index;
    }

    i32 insert(size_t slot, const Key& key, bool parity) {
        i32 index = static_cast<i32>(nodes.size());
        if (index >= cap) throw std::runtime_error("geometry vertex cap reached");
        if (index % 8192 == 0) check_memory(rss);
        Node node;
        node.key = key;
        node.parity = parity;
        nodes.push_back(node);
        hash_table[slot] = index;
        return index;
    }

    void visit(i32 v, const Frame& frame, int depth) {
        if (depth > 200) throw std::runtime_error("outward recursion depth exceeded");
        Key key = nodes[v].key;
        int inward[2]{}, count = 0;
        for (int j=0; j<5; ++j) {
            const Key& other = frame[j];
            int direction = compare_time(other, key);
            if (direction < 0) {
                if (count >= 2) throw std::runtime_error("inward degree exceeded two");
                inward[count++] = j;
                continue;
            }
            if (!direction) throw std::runtime_error("adjacent equality of radii");
            if (sign(i64(other[0])*denominator - numerator, i64(other[1])*denominator) > 0) {
                if (!have_next || compare_time(other, next) < 0) next = other;
                have_next = true;
                continue;
            }
            size_t location = position(other);
            i32 child = hash_table[location];
            if (child < 0) {
                child = insert(location, other, !nodes[v].parity);
                // Move the five neighbour coordinates through the side mirror.
                // The near and far factors on the step vector are 1 and 1+2phi.
                std::array<i64,6> step{}, far{};
                for (int d=0; d<6; ++d) step[d] = i64(other[d])-key[d];
                for (int d=0; d<6; d+=2) {
                    far[d] = step[d]+2*step[d+1];
                    far[d+1] = 2*step[d]+3*step[d+1];
                }
                Frame moved;
                for (int k=0; k<5; ++k) {
                    if (k == j) { moved[k] = key; continue; }
                    const auto& delta = ((k+5-j)%5==1 || (k+5-j)%5==4) ? step : far;
                    for (int d=0; d<6; ++d) moved[k][d] = checked(frame[k][d]+delta[d]);
                }
                visit(child, moved, depth+1);
            }
            Pair& parents = nodes[child].parents;
            if (parents[0] < 0) parents[0] = v;
            else if (parents[1] < 0) parents[1] = v;
            else throw std::runtime_error("too many recorded parents");
        }
        if (count == 2) {
            int j = inward[0], k = inward[1];
            if ((k+5-j)%5 != 1) std::swap(j,k);
            if ((k+5-j)%5 != 1) throw std::runtime_error("nonconsecutive inward pair");
            if (nodes[v].parity) std::swap(j,k);
            nodes[v].first_smaller = frame[j] < frame[k];
        } else if (count != (v == 0 ? 0 : 1)) throw std::runtime_error("incorrect inward degree");
    }

    static std::ofstream output(const fs::path& dir, const std::string& name) {
        std::ofstream stream;
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.open(dir/name, std::ios::binary | std::ios::trunc);
        return stream;
    }

    template<typename T> static void write(std::ofstream& out, const T& data) {
        out.write(reinterpret_cast<const char*>(&data), sizeof(T));
    }

public:
    Geometry(i64 num, i64 den, i32 limit, long rss_limit):
        cap(limit), rss(rss_limit), numerator(num), denominator(den) {
        if (cap < 1 || cap > 4'000'000 || rss < 16 || rss > 400 ||
            numerator < 0 || numerator > 1'000'000'000'000'000LL ||
            denominator < 1 || denominator > 1'000'000)
            throw std::runtime_error("invalid generation limits or cutoff");
        nodes.reserve(cap);
        size_t size = 2;
        while (size*7 < size_t(cap)*10) size *= 2;
        hash_table.assign(size, -1);
        const Key origin{};
        const Frame initial{{{1,0,1,0,0,0}, {1,0,0,0,1,0}, {1,0,-1,0,-1,1},
                             {1,0,1,-1,1,-1}, {1,0,-1,1,-1,0}}};
        insert(position(origin), origin, false);
        visit(0, initial, 0);
    }

    void save(const fs::path& dir) {
        const i32 n = static_cast<i32>(nodes.size());
        std::vector<i32> order(n), remap(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](i32 a,i32 b) {
            const Key& u = nodes[a].key;
            const Key& v = nodes[b].key;
            int cmp = compare_time(u,v);
            return cmp ? cmp<0 : u<v;
        });
        std::vector<Pair> edges;
        edges.reserve(2*size_t(n));
        for (i32 i=0; i<n; ++i) remap[order[i]] = i;
        auto keys = output(dir,"site_keys.i32");
        auto colours = output(dir,"parity.u8");
        auto faces = output(dir,"faces.i32");
        auto shells = output(dir,"shell.i32");
        auto times = output(dir,"times.i32");
        i32 shell = -1, nf = 0;
        for (i32 i=0; i<n; ++i) {
            if (i%8192 == 0) check_memory(rss);
            const Node& node = nodes[order[i]];
            const Key& key = node.key;
            if (i == 0 || compare_time(key, nodes[order[i-1]].key) != 0) {
                ++shell;
                write(times, Pair{key[0],key[1]});
            }
            write(keys,key);
            write(colours, static_cast<uint8_t>(node.parity));
            write(shells,shell);
            auto p = node.parents[0], q = node.parents[1];
            for (auto parent: node.parents) if (parent >= 0) {
                Pair edge{i,remap[parent]};
                if (node.parity) std::swap(edge[0],edge[1]);
                edges.push_back(edge);
            }
            if (q < 0) continue;
            Key opposite;
            for (int d=0; d<6; ++d)
                opposite[d] = checked(i64(nodes[p].key[d])+nodes[q].key[d]-key[d]);
            i32 old = hash_table[position(opposite)];
            if (old < 0) throw std::runtime_error("missing opposite square corner");
            if ((nodes[p].key < nodes[q].key) != node.first_smaller) std::swap(p,q);
            write(faces, std::array<i32,4>{{i,remap[p],remap[old],remap[q]}});
            ++nf;
        }
        if (i64(edges.size()) - n + 1 != nf || !have_next)
            throw std::runtime_error("Euler check or next-shell check failed");
        std::sort(edges.begin(),edges.end());
        auto bonds = output(dir,"edges.i32");
        if (!edges.empty()) bonds.write(reinterpret_cast<const char*>(edges.data()),
                                         static_cast<std::streamsize>(edges.size()*sizeof(Pair)));
        for (auto stream: {&keys,&colours,&faces,&shells,&times,&bonds}) stream->close();
        auto meta = output(dir,"size.txt");
        meta << n << ' ' << edges.size() << ' ' << nf << ' ' << shell+1
             << ' ' << next[0] << ' ' << next[1] << '\n';
        meta.close();
        check_memory(rss);
    }
};

int main(int argc, char** argv) {
    if (argc != 6) { std::cerr<<"usage: compact45 numerator denominator vertex-cap rss-MiB output-dir\n"; return 2; }
    try {
        Geometry g(std::stoll(argv[1]), std::stoll(argv[2]), checked(std::stoll(argv[3])), std::stol(argv[4]));
        g.save(argv[5]);
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}

"""

ORDER_CPP = r"""
// Build a compact deterministic crossed-wire order using the middle diagonal
// of each square. Inputs use native little-endian packed records, as written
// by NumPy .astype("<i4").tofile(...). No dense matrix is allocated.
//
// c++ -O2 -std=c++17 transverse_compact.cpp -o transverse_compact
// transverse_compact edges.i32 faces.i32 parity.u8 slots.i32 [angle.f64]
//
// Edges have two site IDs; CCW faces have four, origin ID is zero. Supplying
// the polar angle of each site in [0,2*pi) reproduces the Python ordering
// when angular comparisons distinguish sites. Without angles, vertex IDs
// determine the order among admissible paths and cycles. Both choices keep
// every middle diagonal within two slots.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Site = std::int32_t;
using Edge = std::array<Site, 2>;
using Face = std::array<Site, 4>;

static void check(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

template <class T>
static std::vector<T> read_array(const fs::path& path, std::size_t n) {
    check(fs::file_size(path) == n * sizeof(T), "An input vector has the wrong byte count");
    std::vector<T> a(n);
    std::ifstream input(path, std::ios::binary);
    check(bool(input.read(reinterpret_cast<char*>(a.data()), n * sizeof(T))),
          "Could not read input vector");
    return a;
}

template <class Record, class Func>
static void scan(const fs::path& path, Func func) {
    check(fs::file_size(path) % sizeof(Record) == 0, "A record file is truncated");
    std::ifstream input(path, std::ios::binary);
    check(bool(input), "Could not open input records");
    std::array<Record, 4096> part;
    while (input.read(reinterpret_cast<char*>(part.data()), sizeof(part)) || input.gcount() > 0) {
        const auto count = input.gcount() / sizeof(Record);
        for (std::streamsize i = 0; i < static_cast<std::streamsize>(count); ++i) func(part[i]);
    }
    check(input.eof() && !input.bad(), "Input record read failed");
}

static std::vector<Site> word_levels(const fs::path& edges, const std::vector<std::uint8_t>& parity) {
    const Site n = static_cast<Site>(parity.size());
    std::vector<std::array<Site, 5>> adj(n);
    std::vector<std::uint8_t> degree(n, 0);
    scan<Edge>(edges, [&](const Edge& edge) {
        const auto u = edge[0], v = edge[1];
        check(u >= 0 && v >= 0 && u < n && v < n && parity[u] != parity[v],
              "Invalid tiling edge");
        check(degree[u] < 5 && degree[v] < 5, "Tiling degree exceeds five");
        adj[u][degree[u]++] = v;
        adj[v][degree[v]++] = u;
    });
    std::vector<Site> level(n, -1);
    std::vector<Site> queue;
    queue.reserve(n);
    queue.push_back(0);
    level[0] = 0;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const auto u = queue[head];
        for (int i = 0; i < degree[u]; ++i) {
            const auto v = adj[u][i];
            if (level[v] < 0) {
                level[v] = level[u] + 1;
                queue.push_back(v);
            }
        }
    }
    check(queue.size() == static_cast<std::size_t>(n), "Tiling graph is disconnected");
    return level;
}

struct Piece {
    Site offset;
    Site length;
    Site min_key_vertex;
};

int main(int argc, char** argv) {
    try {
        check(argc == 5 || argc == 6,
              "Usage: transverse_compact edges.i32 faces.i32 parity.u8 slots.i32 [angle.f64]");
        const std::uint32_t one = 1;
        check(*reinterpret_cast<const unsigned char*>(&one) == 1, "Little-endian input is required");
        const auto nbytes = fs::file_size(argv[3]);
        check(nbytes > 0 && nbytes <= 1400000, "Vertex count is outside the 1,400,000-site memory guard");
        const auto n = static_cast<Site>(nbytes);
        const auto parity = read_array<std::uint8_t>(argv[3], n);
        check(std::all_of(parity.begin(), parity.end(), [](auto p){return p <= 1;}),
              "Parity must have values 0 and 1");
        const auto level = word_levels(argv[1], parity);
        std::vector<Edge> transverse(n, Edge{-1, -1});
        std::vector<std::uint8_t> degree(n, 0), active(n, 0), visited(n, 0);
        scan<Face>(argv[2], [&](const Face& f) {
            int start = 0;
            for (int j = 0; j < 4; ++j) {
                check(f[j] >= 0 && f[j] < n, "Face vertex outside graph");
                active[f[j]] = 1;
                if (level[f[j]] < level[f[start]]) start = j;
            }
            const auto u = f[start], a = f[(start+1)%4], v = f[(start+2)%4], b = f[(start+3)%4];
            check(level[a] == level[u]+1 && level[v] == level[u]+2 && level[b] == level[u]+1,
                  "Square lacks the two middle-level corners");
            check(degree[a] < 2 && degree[b] < 2 && a != b,
                  "Transverse graph degree exceeds two");
            transverse[a][degree[a]++] = b;
            transverse[b][degree[b]++] = a;
        });

        std::vector<double> angle;
        if (argc == 6) {
            angle = read_array<double>(argv[5], n);
            check(std::all_of(angle.begin(), angle.end(), [](double a){return std::isfinite(a);}),
                  "An angular sorting key is nonfinite");
        }
        auto key = [&](Site x) -> double { return angle.empty() ? static_cast<double>(x) : angle[x]; };
        auto before = [&](Site a, Site b) {
            return key(a) < key(b) || (key(a) == key(b) && a < b);
        };
        std::vector<Site> starts;
        starts.reserve(n);
        for (Site i = 0; i < n; ++i) if (active[i]) starts.push_back(i);
        std::sort(starts.begin(), starts.end(), [&](Site a, Site b) {
            if ((degree[a] == 2) != (degree[b] == 2)) return degree[a] != 2;
            return before(a, b);
        });

        // All component walks share one continuous array. The 12-byte piece
        // descriptors avoid allocating an object per component or per vertex.
        std::vector<Site> nodes;
        std::vector<Piece> pieces;
        nodes.reserve(starts.size());
        pieces.reserve(starts.size());
        for (Site start : starts) {
            if (visited[start]) continue;
            const auto offset = static_cast<Site>(nodes.size());
            Site old = -1, here = start, minimum = start;
            while (here >= 0 && !visited[here]) {
                visited[here] = 1;
                nodes.push_back(here);
                if (before(here, minimum)) minimum = here;
                Site next = -1;
                for (int side = 0; side < degree[here]; ++side) {
                    const auto q = transverse[here][side];
                    if (q != old && (next < 0 || before(q, next))) next = q;
                }
                old = here;
                here = next;
            }
            pieces.push_back({offset, static_cast<Site>(nodes.size()) - offset, minimum});
        }
        std::sort(pieces.begin(), pieces.end(), [&](const Piece& a, const Piece& b) {
            const auto u = a.min_key_vertex, v = b.min_key_vertex;
            if (level[u] != level[v]) return level[u] < level[v];
            if (key(u) != key(v)) return key(u) < key(v);
            return a.offset < b.offset;
        });
        std::array<Site, 2> next_slot{0, 0};
        std::vector<Site> slots(n, -1);
        for (const auto& piece : pieces) {
            const auto start = nodes[piece.offset];
            const auto base = next_slot[parity[start]];
            const bool cycle = degree[start] == 2;
            const auto len = piece.length;
            for (Site j = 0; j < len; ++j) {
                Site rank = j;
                if (cycle) rank = j < (len+1)/2 ? 2*j : 2*(len-j)-1;
                slots[nodes[piece.offset+j]] = base + rank;
            }
            next_slot[parity[start]] += len;
        }
        for (Site i = 0; i < n; ++i) if (!active[i]) slots[i] = next_slot[parity[i]]++;
        Site max_gap = 0;
        for (Site i = 0; i < n; ++i) {
            check(slots[i] >= 0, "An active wire was omitted");
            for (int j = 0; j < degree[i]; ++j) {
                max_gap = std::max(max_gap, std::abs(slots[i] - slots[transverse[i][j]]));
            }
        }
        check(max_gap <= 2, "Middle-diagonal bandwidth certificate failed");
        if (fs::exists(argv[4])) {
            for (int i : {1,2,3,5}) {
                if (i < argc) check(!fs::equivalent(argv[i], argv[4]), "Output path aliases an input");
            }
        }
        std::ofstream out(argv[4], std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(slots.data()), n*sizeof(Site));
        out.close();
        check(bool(out), "Writing slots failed");
        std::cout << "vertices=" << n << " rows=" << next_slot[0] << " columns=" << next_slot[1]
                  << " middle_gap=" << max_gap << "\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}

"""

def plot_endpoint_pairs(directory):
    """Plot the saved individual measurements at the largest radius and a standard mass."""
    from matplotlib import pyplot as plt
    with (directory/"results.csv").open(newline="") as inp:
        table=list(csv.DictReader(inp))
    radius=max(float(r["R"]) for r in table)
    row=min((r for r in table if float(r["R"])==radius),key=lambda r:abs(float(r["mu"])-2.25))
    mass=float(row["mu"])
    pairs=[]
    with gzip.open(directory/"raw_pairs.csv.gz","rt",newline="") as inp:
        for r in csv.DictReader(inp):
            if float(r["R"])==radius and float(r["mu"])==mass:
                pairs.append([float(r[k]) for k in ("x","Kinv_0nT","Kinv_1nT","log_ratio_1_over_0")])
    if not pairs:
        return
    x,g0,g1,ratio=np.array(pairs).T
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    a.scatter(x,g0,s=10,facecolors="none",edgecolors="#1878a7",linewidths=.5,label="0 nT")
    a.scatter(x,g1,s=4,color="#b94f2c",alpha=.5,label="1 nT")
    xx=np.linspace(x.min(),x.max())
    for field,color in ((0,"#105883"),(1,"#943711")):
        a.plot(xx,np.exp(float(row[f"log_intercept{field}"])-float(row[f"delta{field}"])*xx),
               color=color,lw=1.2,ls="-" if field==0 else "--")
    a.set(yscale="log",ylabel=r"Connected covariance $G/(T/J)$",title="Individual pairs and fitted lines")
    a.legend(frameon=False)
    b.scatter(x,ratio,s=8,color="#17766d",alpha=.55)
    b.axhline(0,color="#555555",lw=.9)
    b.set(ylabel=r"$\log[G(1\,\mathrm{nT})/G(0)]$",title="Field response of the same pairs")
    for axis in (a,b):
        axis.set_xlabel(r"$x=\log[\chi^2/(\epsilon_s\epsilon_t)]$")
        axis.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"{len(x):,} saved boundary pairs  ·  R = {radius:g}  ·  m²/J = {mass:g}")
    fig.savefig(directory/"endpoint_correlators.png",dpi=170)
    plt.close(fig)


def run_one_radius(g,R,args,work,record,stats_writer,raw_writer,endpoint):
    tick=time.perf_counter()
    n,edges,faces,bd,rho,inner,shell_count=ball_arrays(g,R)
    th=g["angle"][:n]; slots=g["slots"][:n]; row=(g["parity"][:n]==0)
    degree=np.bincount(edges.ravel(),minlength=n)
    pin=(5-degree).astype(float)
    phase,phase_info=coulomb_phases(edges,faces,slots,row,R)
    actual_one=np.cos(phase)
    if actual_one.min()<=0:
        raise ArithmeticError("Nonpositive stiffness on the frozen layout")
    use_all=(len(bd)<=args.all_sources_up_to)
    sources,targets=plan_witten_sample(bd,th,len(bd) if use_all else args.sources,
                                       args.targets,args.seed)
    audit_targets=[witten_audit_targets(int(s),targets,args.seed,args.audit_pairs) for s in sources]
    audit_x=[witten_x(int(s),tar,th,rho) for s,tar in zip(sources,audit_targets)]
    geom=dict(R=R,vertices=n,edges=len(edges),faces=len(faces),radial_shells=shell_count,
              boundary=len(bd),first_readout_shell=inner,
              lowest_readout_radius=float(rho[bd[0]]),sources=len(sources),targets=len(targets),
              all_boundary_sources=(len(sources)==len(bd)),
              all_boundary_targets=(len(targets)==len(bd)),
              per_nT_phase=phase_info,minimum_1nT_weight=float(actual_one.min()))
    results=[]
    checks=[]
    probe_mass=min(args.masses,key=lambda mass:abs(mass-2.25))
    probe_vectors={}
    with np.errstate(invalid="raise"):
        solver=GreenSolver(edges,th,work_dir=work,factor_mib=220)
        geom["factor_nnz_including_diagonal"]=int(solver.nnz)
        for mu in args.masses:
            byfield=[]
            audit_values=[]
            fieldfits=[]
            for field,weight in ((0,np.ones(len(edges))), (1,actual_one)):
                solver.factor(weight,pin,mu)
                moments=[]
                raw_vals=[]
                small=[]
                for idx,source in enumerate(sources):
                    col=solver.column(int(source))
                    moments.append(witten_source_stats(int(source),targets,th,rho,col))
                    raw_vals.append(col[audit_targets[idx]].copy())
                    if n<=128:
                        small.append(col.copy())
                    if endpoint and mu==probe_mass and idx==0:
                        probe_vectors[field]=col.copy()
                if n<=128:
                    c=dense_witten_check(edges,slots,row,phase,pin,mu,field,sources,small)
                    checks.append(dict(test="dense independent inverse and primal projection",
                                       R=R,mu=mu,field_nT=field,**c))
                moments=np.asarray(moments)
                for s,values in zip(sources,moments):
                    stats_writer.writerow([R,mu,field,int(s),int(values[0]),*values[1:]])
                byfield.append(moments)
                audit_values.append(raw_vals)
                fit,_=fit_witten(moments)
                fieldfits.append(fit)
            for idx,source in enumerate(sources):
                for t,x,a,b in zip(audit_targets[idx],audit_x[idx],audit_values[0][idx],audit_values[1][idx]):
                    raw_writer.writerow([R,mu,int(source),int(t),rho[source],rho[t],th[source],
                                         th[t],x,a,b,math.log(b/a)])
            shift=paired_witten_shift(*byfield)
            f0,f1=fieldfits
            results.append(dict(R=R,mu=mu,reference=float(witten_reference(mu)),
                                delta0=f0["delta"],delta1=f1["delta"],shift=shift["delta_shift"],
                                paired_se=shift["paired_jackknife_se"],se0=f0["jackknife_se"],
                                se1=f1["jackknife_se"],vertices=n,boundary=len(bd),
                                n_sources=len(sources),n_available_targets=len(targets),
                                directed_pairs=f0["n_pairs"],r2_0=f0["r_squared"],
                                r2_1=f1["r_squared"],log_rms0=f0["rms_log_residual"],
                                log_rms1=f1["rms_log_residual"],
                                log_intercept0=f0["intercept"],log_intercept1=f1["intercept"]))
        solver.close()
    if endpoint:
        for field,col in probe_vectors.items():
            w=actual_one if field else np.ones(len(edges))
            test=walk_witten_check(edges,w,pin,probe_mass,int(sources[0]),col)
            checks.append(dict(test="independent positive walk sum",R=R,mu=probe_mass,
                               field_nT=field,**test))
            if args.save_column:
                np.save(args.output/f"column_B{field}_vertex{int(sources[0])}.npy",col)
    geom["wall_seconds"]=time.perf_counter()-tick
    geom["cumulative_peak_mib"]=rss_mib()
    record["radii"].append(geom)
    record["checks"].extend(checks)
    print(f"R={R:g}  vertices={n:,}  sources={len(sources)}  targets={len(targets):,}  "
          f"max |phase|={phase_info['max_abs_phase_rad']:.6g}  {geom['wall_seconds']:.1f} s",flush=True)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--radii",nargs="+",type=float,default=[4,6,8,10,11,12,13,13.25])
    p.add_argument("--masses",nargs="+",type=float,default=[0,.25,.5,1,2.25,4])
    p.add_argument("--sources",type=int,default=64,help="one random source per equal-population angular stratum")
    p.add_argument("--targets",type=int,default=0,help="0 = every boundary target; otherwise a fixed uniform subsample")
    p.add_argument("--all-sources-up-to",type=int,default=512,help="use a full source census for small readouts")
    p.add_argument("--audit-pairs",type=int,default=24,help="raw paired examples per source, separate from fitting")
    p.add_argument("--seed",type=int,default=20261206)
    p.add_argument("--output",type=Path,default=Path("witten_results"))
    p.add_argument("--layout-zip",type=Path,help="optionally read wire slots from the original archive")
    p.add_argument("--save-column",action="store_true",help="save complete checked columns at the last radius")
    p.add_argument("--no-plots",action="store_true")
    args=p.parse_args()
    args.radii=sorted(set(args.radii));args.masses=sorted(set(args.masses))
    if not all(2.0<=r<=MASTER_R for r in args.radii):
        p.error("Select radii from 2 to 13.25 with nonempty angular readouts")
    if not all(np.isfinite(mu) and mu>=0 for mu in args.masses):
        p.error("Masses must be finite and nonnegative")
    if not 2<=args.sources<=4096 or args.targets<0 or args.targets==1 or args.audit_pairs<0:
        p.error("Invalid source, target or audit counts")
    if not (0<=args.all_sources_up_to<=4096):
        p.error("Small-ball source census limit must be between 0 and 4096")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose a new or empty output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter()
    import scipy
    record=dict(slots_sha256=SLOT_SHA,model="K=D.T diag(cos(a)) D + diag(5-degree+mu)",
                correlator="inverse precision, i.e. connected G divided by T/J",
                selection="one random ID per angular-rank stratum; census for small readouts",
                fourth_order="mu/(5h²)=X+h²*(X²+2X)/4; X=Delta(Delta-1)",
                seed=args.seed,requested_sources=args.sources,requested_targets=args.targets,
                all_sources_up_to=args.all_sources_up_to,radii=[],checks=[],
                numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0])
    results=[]
    with tempfile.TemporaryDirectory(prefix="witten45-") as wd:
        wd=Path(wd)
        os.environ.setdefault("MPLCONFIGDIR",str(wd/"mpl"))
        os.environ.setdefault("XDG_CACHE_HOME",str(wd/"cache"))
        g=generate_master(wd,args.layout_zip)
        write_table(args.output/"wire_length_maxima.csv",wire_maxima(g))
        with gzip.open(args.output/"source_moments.csv.gz","wt",encoding="utf-8",newline="",
                       compresslevel=2) as sm, gzip.open(args.output/"raw_pairs.csv.gz","wt",
                       encoding="utf-8",newline="",compresslevel=2) as rp:
            stats_writer=csv.writer(sm);raw_writer=csv.writer(rp)
            stats_writer.writerow(["R","mu","B_nT","source","n","sum_x","sum_log_Kinv",
                                   "sum_x2","sum_x_log_Kinv","sum_log_Kinv2"])
            raw_writer.writerow(["R","mu","source","target","rho_s","rho_t","theta_s","theta_t",
                                 "x","Kinv_0nT","Kinv_1nT","log_ratio_1_over_0"])
            for R in args.radii:
                results.extend(run_one_radius(g,R,args,wd,record,stats_writer,raw_writer,
                                              endpoint=(R==args.radii[-1])))
                write_table(args.output/"results.csv",results)
                sm.flush();rp.flush()
                gc.collect()
        if not args.no_plots:
            plot_results(args.output)
            plot_endpoint_pairs(args.output)
    record["elapsed_seconds"]=time.perf_counter()-begin
    record["process_peak_mib"]=rss_mib()
    record["largest_child_peak_mib"]=rss_mib(resource.RUSAGE_CHILDREN)
    (args.output/"validation.json").write_text(json.dumps(record,indent=2)+"\n")
    print(f"Saved {len(results)} paired fits to {args.output}, {record['elapsed_seconds']:.1f} seconds, "
          f"Python process peak {record['process_peak_mib']:.1f} MiB.",flush=True)


if __name__=="__main__":
    main()
