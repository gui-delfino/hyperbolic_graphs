"""Search signed physical square areas first, freeze each snapshot, then test separately."""
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'correlator_radius_search'),str(ROOT/'drift_limited_search/refinement')]
from geometry import graph
from cycle_search import epoch,penalty

def run(seed,shrink,inner,outer,source,outer_shrink=1.,epochs=32):
    with np.load(source) as z:
        radius=float(z['endpoint']);c=graph(radius);s=z['slots'].copy()
        np.testing.assert_array_equal(z['master_ids'],c['ids'])
    order=[side[np.argsort(s[side])] for side in (c['rows0'],c['cols0'])]
    for wires in order: np.testing.assert_array_equal(s[wires],np.arange(len(wires)))
    f=c['F'][:,[0,2,1,3]]; count=len(f);v=f.ravel().copy()
    ep=np.roll(f,-1,axis=1).ravel(); em=np.roll(f,1,axis=1).ravel()
    ep,em=np.where(c['parity'][v],em,ep),np.where(c['parity'][v],ep,em)
    face=np.repeat(np.arange(count),4);ptr=4*np.arange(count+1)
    idx=np.argsort(v,kind='stable'); ip=np.r_[0,np.cumsum(np.bincount(v,minlength=c['n']))]
    def areas():return ((s[f[:,0]]-s[f[:,2]])*(s[f[:,1]]-s[f[:,3]])).astype(float)
    base=areas()
    t=np.clip((c['rho'][f].max(1)-5.19)/.48,0,1)
    strength=shrink+(outer_shrink-shrink)*t
    ref=strength*base
    resid=base-ref
    scale=np.exp((1-t)*np.log(inner)+t*np.log(outer))
    scale*=np.exp(-.85*np.clip(5.15-c['rho'][f].mean(1),0,2))
    inv=1/scale;zero=np.zeros(count)
    obj=np.array([penalty(x,i,0.) for x,i in zip(resid,inv)])
    locked=np.zeros(c['n'],bool); rng=np.random.default_rng(seed)
    for e in range(1,epochs+1):
        temperature=.003*(.00005/.003)**(((e-1)%12)/11)
        epoch(s,*order,ptr,v,ep,em,face,idx,ip,resid,inv,zero,obj,locked,temperature,400000,int(rng.integers(2**31-1)))
        if e in (2,6,12,20,32) or e==epochs:
            np.testing.assert_allclose(areas()-ref,resid,rtol=0,atol=1e-6)
            path=OUT/f'wire_s{seed}_e{e}.npz'
            np.savez_compressed(path,slots=s,master_ids=c['ids'],endpoint=radius,seed=seed,epoch=e,shrink=shrink,inner=inner,outer=outer,outer_shrink=outer_shrink,initial=str(source))
            print(path.name,flush=True)
if __name__=='__main__':
    seed,shrink,inside,outside,fn,*optional=sys.argv[1:]
    with threadpool_limits(1):
        run(int(seed),float(shrink),float(inside),float(outside),fn,*(float(x) if k==0 else int(x) for k,x in enumerate(optional)))
