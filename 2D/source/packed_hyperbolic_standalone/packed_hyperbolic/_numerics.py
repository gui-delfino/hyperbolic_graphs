"""Numerical kernels from the finite {4,5} wire calculations.

Includes the C++ sparse LDL solver with signed stiffness support.
"""

import numpy as np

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
                if(!std::isfinite(w)) throw std::runtime_error("invalid bond stiffness");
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
                if(!std::isfinite(l) || end>=lp[i+1]) throw std::runtime_error("checked LDL structure/sign failed");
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
