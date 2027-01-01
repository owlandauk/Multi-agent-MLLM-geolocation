"""Cross-cohort unlabeled proxy for gains from N/V; bridges V43 to HD observations."""
import sys,json,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'calibration44'))
from confirm import *
from spatial_world import features,initial,symbols
from stability43 import scoring_table
from context43 import LAB
from cache43 import read
from robust42 import lower

@lru_cache(None)
def donors():
    # Historical full-frame re-read is a separate, imperfect witness. No target
    # imagery, ground truth, or evaluation outputs enter these reward tables.
    raw,_=read(ROOT/'cache')
    out={}
    with gzip.open(LAB/'.replay_cache/geo_research_dec26/replay.json.gz') as f:
        idx=json.load(f)
    for ds in sets[:2]:
        lookup={r['tie']:r['id'] for r in idx[ds]['rows']}
        b,pos=source(ds)
        ids=[lookup[t] for t in b.tie]
        ii=np.flatnonzero([i in raw for i in ids])
        assert len(ii)==2000
        q=np.array([raw[ids[i]]['full'] for i in ii])
        # Counterfactual outputs are permitted only on historical paid episodes.
        terminals=np.stack([coordinates(ds,np.full(len(b.i),j))[ii] for j in range(4)],1)
        grades=(geo(terminals,q[:,None])[:,:,None]<=RADII).astype(float)
        active=b.i>=0
        z=8*symbols(b,pos,1,active,'reply')+symbols(b,pos,2,active,'reply')
        out[ds]=NS(g=b.group[ii],t=b.tie[ii],f=features(initial(b))[ii],z=z[ii],
                    delta=grades-grades[:,:1],q=q,base=terminals[:,0])
    return out

@lru_cache(None)
def episodes(ds):
    b=source('complete' if ds=='disjoint' else ds)[0]
    rows=[]
    for name,e in donors().items():
        if name==ds:continue
        keep=~(np.isin(e.g,b.group)|np.isin(e.t,b.tie))
        rows.append([x[keep] for x in (e.g,e.t,e.f,e.z,e.delta,e.q,e.base)])
    g,t,f,z,delta,q,base=map(np.concatenate,zip(*rows))
    assert not np.isin(g,b.group).any() and not np.isin(t,b.tie).any()
    # Downweight recurring outputs of the witness across many images.
    _,u,cnt=np.unique(np.round(q,2),axis=0,return_inverse=True,return_counts=True)
    wt=1/np.sqrt(1+cnt[u.ravel()]/(.005*len(q)))
    return NS(g=g,t=t,f=f,z=z,delta=delta,wt=wt)

def forecast(ds,importance=3,damage=1.,discount=True):
    e=episodes(ds);b=source(ds)[0]
    weights=np.array([1.,1.,importance,1.,1.])
    d=(np.maximum(e.delta,0)+damage*np.minimum(e.delta,0))@weights/weights.sum()
    if discount:d*=e.wt[:,None]
    x=features(initial(b))
    uniq,index=np.unique(x,axis=0,return_inverse=True)
    rows=np.column_stack([np.ones(len(d)),d])
    def tally(col,n):
        c=np.zeros((n,64,5))
        np.add.at(c,(col,e.z),rows)
        return c
    law=tally(np.zeros(len(d),int),1)/len(d)
    for tr,te in zip(e.f.T,uniq.T):
        c=tally(tr,max(tr.max(),te.max())+1)[te]
        law=(c+48*law)/(c[:,:,0].sum(1)[:,None,None]+48)
    return law.reshape(-1,8,8,5),index.ravel()

def augment_gain(c,h,alpha):
    # Apply net gain once to the terminal utility, then back up the difference
    # for the second query conditional on the actual first observation.
    law,ix=h
    first={};later={};one=c.tables.one.copy()
    for a in (1,2):
        tab=law if a==1 else law.transpose(0,2,1,3)
        mass=tab[...,0].sum(2)
        pay=tab[...,1:].sum(2)/mass[:,:,None].clip(1.e-12)
        avg=tab[...,1:].sum((1,2))
        # Unobserved bins inherit the unconditional estimate.
        ratio=mass/(mass+.05)
        pay=avg[:,None]+(pay-avg[:,None])*ratio[:,:,None]
        first[a]=c.first[a]+alpha*pay[ix,:,a]
        later[a]=c.tables.later[a]+alpha*(pay[ix,:,3]-pay[ix,:,a])
        one[:,a-1]=lower(first[a],c.p[a],.1)-PRICES[a-1]
    return reprice(NS(**(vars(c)|dict(first=first,tables=NS(one=one,later=later)))),np.zeros(2))

def run(ds):
    b,pos=source(ds);m,old=freeze(ds);c=components(ds)
    base=hits(ds,old);table=scoring_table(ds)
    print(ds,'history',len(episodes(ds).g),flush=True)
    out={}
    for tag,opts in [('all',{}),('neutral',dict(importance=1)),('harm',dict(damage=2)),('raw',dict(discount=False))]:
        h=forecast(ds,**opts)
        for a in (.025,.1,.25):
            w=augment_gain(c,h,a)
            k,o=replay(b,pos,w,PRICES,CAP[ds],chunk=256)
            assert budget(k)==budget(m)
            out[tag,a]=np.r_[(k!=m).sum(),(table[k,b.i]-base).sum(0)]
    return out
if __name__=='__main__':
    data=[run(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
