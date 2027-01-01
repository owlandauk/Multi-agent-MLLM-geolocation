"""Purchased 7B predictions, alternatives and fixed gazetteer lookups only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from final42 import *
from v37_data import access37,lookup15,RADII,geoinfo
from places39 import read39
from envelope42 import unit,toward
from scipy.spatial import cKDTree

def inputs43(ds,m,used):
    b,pos=source(ds)
    s=visible(b,m>=2,m%2==1)
    g=access37(ds,b,s)
    city,w,match=read39(ds,b,s)
    x=np.where(s.ok[:,:,None],b.P,np.nan)
    alt=lookup15(ds,b)[1][:,:6]
    lex=g.places
    p=pos[b.i,used]
    return NS(i=b.i,s=s,g=g,city=city,w=w,match=match,x=x,alt=alt,lex=lex,p=p,
              anchor=b.a,m=m,used=used,stop=pos[:,0])

@lru_cache(None)
def original(ds):
    a,u,o=outputs(ds,candidate(ds))
    return inputs43(ds,a['plan'],u['plan'])

def hits(ds,pt):
    truth=load(ds)[0]
    return (geo(pt,truth.gt)[:,None]<=RADII).astype(np.int8)

def coverage(ds):
    r=original(ds)
    b,_,_,ref=load(ds)
    e=hits(ds,r.p)
    diff=(ref['eight'][:,2]>e[:,2])
    miss=e[:,2]==0
    def close(x):return (geo(x,b.gt[:,None])<=200).any(1)
    accum=np.zeros_like(miss)
    print(ds,'miss',miss.sum(),'vs8',diff.sum(),flush=True)
    for tag,x in [('D',r.x[:,:6]),('G',r.x[:,6:7]),('V',r.x[:,7:8]),('N',r.x[:,9:]),('lex',r.lex),('alt',r.alt),('city',r.city)]:
        k=close(x)
        print(tag,(k&miss).sum(),(k&diff).sum(),'new',(k&miss&~accum).sum(),(k&diff&~accum).sum())
        accum|=k
    good=np.isfinite(r.p[:,0])
    print('covered',sum(miss&accum),sum(diff&accum),'valid',good.sum())
if __name__=='__main__':
    for ds in sets:coverage(ds)
