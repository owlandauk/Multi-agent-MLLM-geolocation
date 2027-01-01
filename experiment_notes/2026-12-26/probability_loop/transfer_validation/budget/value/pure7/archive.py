"""Pure 7B replay. Qwen3 appears only in the comparison metrics."""
import sys,gzip,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dv_replay import ref
from value_inference import (FusionAgent,First,SequentialPlanner,REGIONAL,
  STREETS,CITY_LEVEL,acquire_names,distance,EMPTY,take,d,matrix,first_stage)
from workflow import ProposalAgent7B,HierarchyAgent7B
from dispatch import center,xy,country,haversine
from cross_inference import final_point
from correlated_routing import regional
from dataclasses import replace

ROOT=ref.ROOT/'pure7'
ROOT.mkdir(exist_ok=True)
DEV=('im2gps3k','yfcc4k','original')
ALL=(*DEV[:2],'complete','remaining','disjoint')
RADII=np.array([1,25,200,750,2500])

def generate(name):
    old=ref.cohort(name,'345')
    tag='yfcc26k' if name=='complete' else name
    raw=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))[tag]['rows']
    bytie={row['tie']:row for row in raw}
    records=[bytie[t] for t in old.tie]
    # No verifier field, labels, Qwen3 or IDs enter candidate generation.
    src=[{k:r[k] for k in 'BCGVN'} for r in records]
    n=len(src);i=np.arange(n)
    prop=ProposalAgent7B(*(lambda j,k=k:src[j][k] for k in 'BCG'))
    paid=np.zeros(n,bool)
    def names(j):
        if d(rows[j].a,rows[j].g)<2000:return [EMPTY]*5
        paid[j]=True
        return src[j]['N']
    hh=HierarchyAgent7B(lambda j:src[j]['V'],names)
    rows=[FusionAgent(j,prop,hh) for j in i]
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in rows]),
        np.array([distance(r.a,r.g) for r in rows]),np.array([r.g[4] in CITY_LEVEL for r in rows]),
        np.array([next((j for j,c in enumerate(r.direct) if c is r.a),0) for r in rows]),old.tie)
    nm=acquire_names(rows,True)
    P=[[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']] for r in src]
    D=matrix(P)
    co=np.array([[country(p) for p in t] for t in P])
    _,co=np.unique(co,return_inverse=True)
    co=co.reshape(n,-1)
    # country() returns '' for missing values, which sorts first.
    spec=np.array([[p[4] in CITY_LEVEL|STREETS for p in t] for t in P])
    street=np.array([r['V'][4] in STREETS for r in src])
    def priority(sl,dst):
        opt=replace(REGIONAL,sl=sl,dst=dst)
        q,_=SequentialPlanner(opt).initial(e,nm)
        return first_stage(D[:,:7,:7],e.medoid,q)
    q=np.stack([priority(s,t) for s in (False,True) for t in (False,True)])
    # Freeze previous routing mask. Extra names at >=2000 km can be requested
    # lazily even if the early gate skipped them on invalid inputs.
    for r in rows:r.decide(False)
    def branch(v,m):
        book=[];start=[]
        for j,r in enumerate(rows):
            r.v=src[j]['V'] if v else EMPTY
            r.names=src[j]['N'] if m else None
            coord=final_point(r,v,False)
            t=(*r.direct,r.g,r.v,EMPTY,*(r.names or [EMPTY]*5))
            k=next((k for k,p in enumerate(t) if xy(p)==coord),0)
            start.append(k)
        vis=D.copy()
        if not v:vis[:,7,:]=vis[:,:,7]=1.e6
        if not m:vis[:,9:,:]=vis[:,:,9:]=1.e6
        return regional(vis,np.array(start),e.city,spec[:,7]&v)
    init=np.stack([branch(v,m) for v in (False,True) for m in (False,True)])
    # Join ground truth and comparison-only arrays after every branch is fixed.
    loc=np.array([[xy(p) or [np.nan]*2 for p in t] for t in P])
    gt=np.array([r['gt'] for r in records])
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]/'offline_v4')); from replay import geo
    hit=(geo(loc,gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    base=hit[i,init[2*take(q[3],i>=0,old.tie,old.vquota)+paid,i]]
    np.savez(ROOT/(name+'.npz'),D=D,co=co,spec=spec,street=street,hit=hit,med=old.med,
             group=old.group,tie=old.tie,a=e.medoid,q=q,paid=paid,init=init,vlim=old.vquota)
    print(name,n,old.vquota,paid.sum(),base.sum(0),flush=True)

def read(name):
    ds=name if name in ALL[:2] else 'complete'
    with np.load(ROOT/(ds+'.npz')) as file:b=SimpleNamespace(**file)
    if name!=ds:
        t=ref.cohort(name,'345')
        ids=np.argsort(b.tie)[np.searchsorted(np.sort(b.tie),t.tie)]
        for k in ('D','co','spec','street','hit','med','group','tie','a','paid'):
            setattr(b,k,getattr(b,k)[ids])
        b.init=b.init[:,ids];b.q=b.q[:,ids];b.vlim=t.vquota
        assert np.array_equal(b.group,t.group) and np.array_equal(b.tie,t.tie)
    b.i=np.arange(len(b.a));b.vlim=int(b.vlim)
    b.nlim=int(b.paid.sum())
    b.v=take(b.q[3],b.i>=0,b.tie,b.vlim)
    b.old=b.init[2*b.v+b.paid,b.i]
    b.ref=b.hit[b.i,b.old]
    b.seven=b.hit[b.i,b.a]
    return b

if __name__=='__main__':
    for name in sys.argv[1:]:generate(name)
