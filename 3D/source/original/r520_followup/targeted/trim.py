"""Shorten all face diagonals by omitting outer sites and moving new leaves to the end."""
from pathlib import Path
import sys
import numpy as np
from target import ROOT,OUT
from geometry import graph
def build(source,r):
    c=graph(r)
    with np.load(source) as z:
        ids=z['master_ids'];loc=np.searchsorted(ids,c['ids'])
        np.testing.assert_array_equal(ids[loc],c['ids'])
        p=z['slots'][loc];s=p.copy()
    for group in (c['rows0'],c['cols0']):
        order=group[np.argsort(s[group])]
        leaf=c['deg'][order]==1
        s[np.r_[order[~leaf],order[leaf]]]=np.arange(len(order))
    f=c['F'];area=lambda a:np.abs((a[f[:,0]]-a[f[:,1]])*(a[f[:,2]]-a[f[:,3]]))
    assert np.all(area(s)<=area(p))
    path=OUT/f'{Path(source).stem}_trim{r}.npz'
    np.savez_compressed(path,master_ids=c['ids'],slots=s,endpoint=r,source=str(source),all_elementary_faces_weakly_smaller=True)
if __name__=='__main__':
    for source in sys.argv[1:]:
        for radius in [5.95,5.97,6.0]:
            build(Path(source),radius)
