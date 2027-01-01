"""Diagnose opportunity for street-level refinement using initial observations only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration51'))
from frontier51 import *
from robust42 import lower
K=(100,75)

def modes(b):
    d=b.D[:,:6,:6]
    groups=np.stack([(d<=r).sum(2).max(1) for r in [1,25,200,750]],1)
    near=b.D[b.i,b.a,6]
    return np.select([groups[:,0]>=4,(groups[:,1]>=4)&(near<=25),groups[:,1]>=4,groups[:,2]>=4,groups[:,3]>=4],np.arange(5),5)

def profile(ds):
    b=source(ds)[0];g=modes(b)
    w=inputs48(ds,1200)
    full=route(ds,w,(100,100))['plan']
    red=route(ds,w,K)['plan']
    # Post-hoc only: how many opportunities were left in each group?
    t=table50(ds)[0]
    gain=t[(red%2)+2,b.i]-t[red%2,b.i]
    print(ds,'V25 lost | unqueried | purchased')
    for j in range(6):
        vals=[]
        for mask in [(full>red),(red<2),(red>=2)]:
            x=gain[mask&(g==j)]
            vals.append((len(x),x.sum(0).tolist()))
        print(j,*vals,flush=True)
if __name__=='__main__':
    for ds in sets:profile(ds)
