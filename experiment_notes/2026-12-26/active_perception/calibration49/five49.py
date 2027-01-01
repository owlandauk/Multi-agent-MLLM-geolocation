"""Five-sample-only budget control. No optional target observations, deterministic B or G."""
from caps49 import *
from v37_data import access37, country, CITY_LEVEL
from gaz import place
from lock8 import center
from context43 import LAB
from collections import Counter,defaultdict
import json,gzip

@lru_cache(None)
def metadata():
    with gzip.open(LAB/'.replay_cache/geo_research_dec26/replay.json.gz') as f:raw=json.load(f)
    return {name:{r['tie']:r for r in raw[tag]['rows']} for name,tag in zip(sets[:3],('im2gps3k','yfcc4k','yfcc26k'))}

def key(x):return place(x[3]),country(x)
@lru_cache(None)
def history(ds):
    src='complete' if ds=='disjoint' else ds
    block=metadata()[src]
    rejected={r['id'] for r in block.values()}
    authors={r['group'] for r in block.values()}
    codes=defaultdict(Counter)
    for name in sets[:3]:
        if name==src:continue
        for tie,r in metadata()[name].items():
            if tie in block or r['id'] in rejected or r['group'] in authors:continue
            g=r['G'];k=key(g)
            if all(k) and g[4] in CITY_LEVEL and None not in g[:2]:codes[k][tuple(g[:2])]+=1
    return {k:c.most_common()[0][0] for k,c in codes.items() if c.most_common()[0][1]>=.8*sum(c.values())}

def observe(ds):
    b=source(ds)[0]
    table=metadata()['complete' if ds=='disjoint' else ds]
    five=[table[t]['C'] for t in b.tie]
    pts=np.array([[r[:2] for r in row] for row in five],float)
    assert pts.shape==(len(b.i),5,2)
    np.testing.assert_allclose(pts,b.P[:,1:6],equal_nan=True,atol=1.e-6)
    mask=np.zeros((len(b.i),14),bool)
    mask[:,1:6]=np.isfinite(pts).all(2)
    aux=access37(ds,b,NS(ok=mask))
    db=history(ds)
    loc=np.array([[db.get(key(r),(np.nan,np.nan)) for r in row] for row in five])
    loc[~mask[:,1:6]]=np.nan
    # Compare exactly to the frozen spherical medoid, abstain on a parse failure.
    medoid=center.__globals__['medoid']
    med=np.array([medoid([tuple(p) for p in row[valid]]) if valid.any() else (np.nan,np.nan)
                  for row,valid in zip(pts,mask[:,1:6])])
    return NS(pts=pts,geo=aux.places[:,1:6],loc=loc,med=med,i=b.i)

def candidates(o):
    x=o.pts
    # Geocodes are alternate interpretations of the same sample, never extra votes.
    for source_name,loc in [('static',o.geo),('archive',o.loc),
            ('both',np.where(np.isfinite(o.loc),o.loc,o.geo))]:
        dist=geo(x,loc)
        y=np.where((dist<=200)[:,:,None],loc,x)
        q=np.concatenate([o.med[:,None],y],1)
        orig=geo(o.med[:,None],x)
        d=geo(q[:,:,None],x[:,None])
        after=geo(q[:,:,None],y[:,None])
        # Ensure none of the directly witnessed coarser hits are broken by snapping.
        safe=~np.logical_or.reduce([((d>r)&(orig[:,None]<=r)).any(2) for r in RADII[2:]])
        current=(orig<=.01)
        idx=current.argmax(1)
        near=y[o.i,idx]
        close=geo(o.med,near)
        yield source_name+'_snap',np.where((close<=25)[:,None],near,o.med)
        for label,support in [('lex',after),('equal',d)]:
            v=sum(1/(1+(support/h)**2) for h in RADII[1:])
            score=np.nansum(v,axis=2)
            sel=np.where(safe,score,-1.).argmax(1)
            pred=q[o.i,sel]
            yield source_name+'_'+label,pred
        yield source_name+'_upper',q

def compare(ds):
    o=observe(ds)
    preds=dict(candidates(o))
    y=load(ds)[3];base=hits(ds,o.med)
    np.testing.assert_array_equal(y['five'],base)
    truth=load(ds)[0].gt
    def oracle(q):return (geo(q,truth[:,None])[:,:,None]<=RADII).any(1)
    def rate(h):
        draws=bootstrap(dict(plan=h,five=y['five'],eight=y['eight']),source(ds)[0].group,['five','eight'])
        return np.mean((draws>0).all((1,2))).round(4)
    print(ds,'5 minus 8', (base-y['eight']).sum(0),'raw oracle',oracle(o.pts).sum(0),'8',y['eight'].sum(0))
    for k,q in preds.items():
        h=oracle(q).astype(np.int8) if q.ndim==3 else hits(ds,q)
        print(k,'-7B',(h-base).sum(0),'-8B',(h-y['eight']).sum(0),'joint',rate(h),flush=True)
if __name__=='__main__':
    for ds in sets:compare(ds)
