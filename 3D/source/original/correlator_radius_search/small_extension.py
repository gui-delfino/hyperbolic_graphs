"""Freeze a finite list of short area-only extensions, then project each snapshot."""
import sys
import numpy as np
from geometry import HERE,graph
from search import extend,sweeps,add_face_incidence,positions
from project import project
from threadpoolctl import threadpool_limits

def run(radius,initial,seed):
    c=graph(radius);F=c['F'];orders=extend(c,initial,-1,True,3);p=positions(c,*orders);add_face_incidence(c)
    birth=c['rho'][F].max(1);scale=6500*np.exp(.7*np.maximum(0,birth-5))*1.45**(-np.clip(5-birth,0,2));weight=(4e4/scale)**2
    gen=np.random.default_rng(seed);snapshots=[(0,p.copy())]
    for epoch in range(12):
        temp=.02*(.000001/.02)**((epoch%16)/15)
        sweeps(*orders,p,F,c['vf_ptr'],c['vf_ids'],weight,3*scale,temp,600000,int(gen.integers(2**31-1)))
        if epoch+1 in [1,2,4,7,12]:snapshots.append((epoch+1,p.copy()))
    for ep,pp in snapshots:
        path=HERE/f'candidate_R{radius:g}_s{seed}_ep{ep}.npz'
        np.savez_compressed(path,slots=pp,master_ids=c['ids'],endpoint=radius,seed=seed,initial=initial,phase_free_epoch=ep)
        a,err=project(c,pp);print(ep,max(abs(a)),np.count_nonzero(abs(a)>np.pi/2),path.name,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):run(float(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
