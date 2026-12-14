"""Bounded sparse Green columns for fixed-reference boundary dimension fits."""
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compute_three_magnetic_figures as model
from inherited_radius_witten import regression
from scalable_layout.shell_orbits import orbit_labels


@njit(cache=True)
def _predictor(targets, sources, unit, rho):
    """Centered predictor, with diagonals set to zero for exclusion."""
    result = np.empty((len(targets), len(sources)))
    for i, t in enumerate(targets):
        for j, s in enumerate(sources):
            if t == s:
                result[i,j] = 0.
            else:
                d0 = unit[t,0]-unit[s,0]
                d1 = unit[t,1]-unit[s,1]
                d2 = unit[t,2]-unit[s,2]
                result[i,j] = np.log(d0*d0+d1*d1+d2*d2) - np.log(4.) + rho[t]+rho[s]-8.
    return result


@njit(cache=True)
def _accumulate(targets, sources, x, solution):
    """All off-diagonal target/source pairs, including explicit sign counts."""
    s = np.zeros((6, len(sources)))
    negatives = np.zeros(len(sources), dtype=np.int64)
    zeros = np.zeros(len(sources), dtype=np.int64)
    least = np.inf
    for i, t in enumerate(targets):
        for j, source in enumerate(sources):
            if t == source:
                continue
            value = .01*solution[t,j]
            if not np.isfinite(value) or not np.isfinite(x[i,j]):
                raise ValueError('Nonfinite covariance or angular predictor')
            least = min(least, value)
            if value <= 0.:
                negatives[j] += value<0.
                zeros[j] += value==0.
                continue
            y = np.log(value)+20.
            z = x[i,j]
            s[0,j] += 1.
            s[1,j] += z
            s[2,j] += y
            s[3,j] += z*z
            s[4,j] += z*y
            s[5,j] += y*y
    return s, negatives, zeros, least


class FieldSolver:
    """One graph and field, sorted boundary sites and the historical 1024 sources.

    Work storage per block scales as N times block_size. An optional cache holds
    the mass-independent angular predictors only if the full cache fits its cap.
    Use a single BLAS thread when calling this class on machines with limited RAM.
    """
    def __init__(self,cx,phases_per_nT,probes,field,radius=None,block_size=32,predictor_cache_mib=96):
        self.radius = float(cx['ball'].radius if radius is None else radius)
        self.field = float(field)
        self.block_size = int(block_size)
        if self.block_size<1 or predictor_cache_mib<0:
            raise ValueError('Invalid work budget')
        self.targets = np.asarray(probes['ids'],dtype=np.int64)
        self.original = np.asarray(probes['source_ids'],dtype=np.int64)
        if len(np.unique(self.original))!=len(self.original) or not np.isin(self.original,self.targets).all():
            raise ValueError('Source vertices must be distinct boundary sites')
        self.u = np.asarray(cx['edge_u'])
        self.v = np.asarray(cx['edge_v'])
        self.n = len(cx['X'])
        self.pin0 = 12 - np.asarray(cx['deg'],dtype=float)
        angle = self.field*np.asarray(phases_per_nT)
        weights = np.cos(angle)
        full_ids = np.arange(self.n)
        diagonal = self.pin0 + np.bincount(self.u,weights,minlength=self.n)+np.bincount(self.v,weights,minlength=self.n)
        self.base = csc_matrix((np.r_[-weights,-weights,diagonal],
                              (np.r_[self.u,self.v,full_ids],np.r_[self.v,self.u,full_ids])),
                             shape=(self.n,self.n))
        self.elimination_order = None
        self.diagonal = diagonal
        self.force = np.bincount(self.u,np.sin(angle),minlength=self.n)-np.bincount(self.v,np.sin(angle),minlength=self.n)
        self.lam0,err,_=model.smallest_eigenpair(self.base)
        if err>1.e-7:
            raise ArithmeticError('Lowest eigenpair residual exceeds tolerance')
        self.sources = self.original
        self.lookup = np.arange(len(self.sources))
        if self.field==0.:
            labels=orbit_labels(cx)
            in_target=np.bincount(labels[self.targets],minlength=labels.max()+1)
            sizes=np.bincount(labels)
            if not np.all((in_target==0)|(in_target==sizes)):
                raise ValueError('Symmetry compression requires complete target orbits')
            _,which,self.lookup=np.unique(labels[self.original],return_index=True,return_inverse=True)
            self.sources = self.original[which]
        self.multiplicity=np.bincount(self.lookup)
        self.rho = np.arccosh(np.maximum(cx['X'][:,0],1.))
        xyz = np.asarray(cx['X'][:,1:],dtype=float)
        self.unit = np.zeros_like(xyz)
        self.unit[self.targets] = xyz[self.targets]/np.linalg.norm(xyz[self.targets],axis=1)[:,None]
        self.blocks = []
        cache = len(self.targets)*len(self.sources)*8 <= predictor_cache_mib*1024**2
        for start in range(0,len(self.sources),self.block_size):
            src = self.sources[start:start+self.block_size]
            self.blocks.append((start,src,_predictor(self.targets,src,self.unit,self.rho) if cache else None))

    def _factor(self, kernel, default_factorization=False):
        """Reuse the graph's fill-reducing order; refactor all numerical values."""
        if self.elimination_order is None or default_factorization:
            # Large relaxed supernodes do dense work on structural zeros in
            # this graph. A smaller relaxation changes storage and arithmetic
            # grouping only; SuperLU still performs numerical pivoting.
            lu = splu(kernel, permc_spec='MMD_AT_PLUS_A',
                      relax=None if default_factorization else 1)
            inverse = lu.perm_c.copy()
            self.elimination_order = np.argsort(inverse), inverse
            return lu, lu.perm_r, lu.perm_c, lu.solve

        order, inverse = self.elimination_order
        lu = splu(kernel[order, :][:, order].tocsc(), permc_spec='NATURAL', relax=1)
        # SuperLU permutations map old indices to factor indices. Original
        # site i is now at inverse[i], including when numerical row pivots occur.
        def solve(rhs):
            return lu.solve(rhs[order])[inverse]

        return lu, lu.perm_r[inverse], lu.perm_c[inverse], solve

    def fit(self,mass,*,return_replicates=False):
        try:
            return self._fit(mass,return_replicates=return_replicates)
        except (ArithmeticError, RuntimeError):
            # Retry with a fresh unconstrained ordering if factorization or
            # any covariance verification fails for a particular mass.
            self.elimination_order = None
        return self._fit(mass, default_factorization=True,return_replicates=return_replicates)

    def _fit(self,mass,default_factorization=False,return_replicates=False):
        """Solve the shifted kernel directly and fit every distinct measured pair."""
        mu = float(mass)
        lam = self.lam0+mu
        row=dict(R=self.radius,B_nT=self.field,mu=mu,model='fixed_reference_gaussian',
                 Delta_Witten=float(model.h3_lattice_delta(mu,1)),lambda_min=lam,
                 n_sources=len(self.original),n_targets=len(self.targets),n_representatives=len(self.sources),
                 n_pairs=(len(self.targets)-1)*len(self.original))
        if lam<1.e-9:
            return dict(row,status='unstable_Hessian',Delta=None,Delta_jackknife_stderr=None)
        kernel=self.base.copy()
        kernel.setdiag(self.diagonal+mu)
        lu,perm_r,perm_c,solve=self._factor(kernel,default_factorization)
        mean=solve(self.force)
        L,U=lu.L,lu.U
        factors=(L.indptr,L.indices,L.data,U.indptr,U.indices,U.data,perm_r,perm_c)
        sums=np.empty((6,len(self.sources)))
        symmetry=np.empty((len(self.sources),len(self.sources)))
        minimum=np.inf
        neg=zero=0
        resid=refcheck=relcheck=0.
        for start,src,x in self.blocks:
            stop=start+len(src)
            rhs=np.zeros((self.n,len(src)))
            rhs[src,np.arange(len(src))]=1.
            sol=model.solve_sparse_lu_rows(*factors,rhs)
            sol+=model.solve_sparse_lu_rows(*factors,rhs-kernel@sol)
            resid=max(resid,float(np.max(np.abs(rhs-kernel@sol))))
            # SciPy's triangular solve uses a different implementation. Compare
            # all boundary entries of one independently refined column per block.
            alternate=solve(rhs[:,0])
            alternate+=solve(rhs[:,0]-kernel@alternate)
            diff=abs(alternate[self.targets]-sol[self.targets,0])
            refcheck=max(refcheck,float(np.max(diff)))
            relcheck=max(relcheck,float(np.max(diff/np.maximum(abs(alternate[self.targets]),1e-300))))
            symmetry[:,start:stop]=sol[self.sources]
            if x is None:
                x=_predictor(self.targets,src,self.unit,self.rho)
            moments,nh,zh,minimum_block=_accumulate(self.targets,src,x,sol)
            sums[:,start:stop]=moments
            minimum=min(minimum,minimum_block)
            neg+=int(nh @ self.multiplicity[start:stop])
            zero+=int(zh @ self.multiplicity[start:stop])
        scale=np.maximum(np.maximum(abs(symmetry),abs(symmetry.T)),1e-300)
        reciprocity=float(np.max(abs(symmetry-symmetry.T)/scale))
        if resid>1.e-9 or relcheck>1.e-7 or reciprocity>1.e-7:
            raise ArithmeticError(f'Covariance verification failed: residual {resid}, relative solve {relcheck}, reciprocity {reciprocity}')
        mean_pinned=float(np.max(abs(mean[(self.pin0+mu)>0])))
        mean_edge=float(np.max(abs(mean[self.u]-mean[self.v])))
        thermal=float(np.sqrt(.02/lam))
        row.update(negative_pairs=neg,zero_pairs=zero,min_G=minimum,linear_residual=resid,
                   scipy_solve_discrepancy=refcheck,scipy_solve_relative_error=relcheck,
                   reciprocity_error=reciprocity,max_abs_mean_pinned=mean_pinned,max_abs_mean_edge=mean_edge,
                   thermal_bound=thermal,small_phase_checks_passed=max(mean_pinned,mean_edge,thermal)<=.35)
        if neg or zero:
            return dict(row,status='nonpositive',Delta=None,Delta_jackknife_stderr=None)
        if int(sums[0] @ self.multiplicity)!=row['n_pairs']:
            raise AssertionError('Inconsistent number of signed pairs')
        dimension,se,r2,replicates=regression(sums[:,self.lookup])
        if return_replicates:
            row['source_replicates']=replicates
        return dict(row,status='positive_fit',Delta=dimension,Delta_jackknife_stderr=se,r_squared=r2)
