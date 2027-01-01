"""Geographic consistency via a fixed, label-free settlement gazetteer."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration49'))
from caps49 import *
from scipy.spatial import cKDTree
import geonamescache

@lru_cache(None)
def settlements():
    assert geonamescache.__version__=='3.0.0'
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    count=np.array([r['population'] for r in cities],float)
    return NS(x=coords,pop=count,tree=cKDTree(unit(coords)))

def distance(pt):
    gaz=settlements()
    f=np.isfinite(pt).all(-1)
    out=np.full(f.shape,np.inf)
    out[f]=gaz.tree.query(unit(pt[f]))[0]*6371.
    return out

def start(ds):
    b=source(ds)[0];m=solve(ds,plan(ds))
    s,x,prior=base(ds,m)
    old=accept(s,prior,starting_point(ds))[0]
    return s,x,old

def diagnose(ds):
    s,x,old=start(ds)
    b=source(ds)[0]
    h=hits(ds,old)
    alt=geo(s.q,load(ds)[0].gt[:,None])<=200
    win=alt.any(1)&~h[:,2].astype(bool)
    d=distance(old)
    a=geo(old[:,None],s.r.x[:,:6])
    direct=(a<=1).any(1)
    edge=(d>25)
    for k,v in [('all',d>=0),('25',edge),('100',d>100),('25within',edge&direct),('synthetic',edge&~direct)]:
        print(ds,k,'n',v.sum(),'200 acc',h[v,2].mean().round(3),'alt',sum(win&v))
    print('200 best dist percentiles',np.percentile(np.where(alt,distance(s.q),np.inf).min(1)[win],[25,50,75,90]).round(2),flush=True)

if __name__=='__main__':
    for ds in sets:diagnose(ds)
