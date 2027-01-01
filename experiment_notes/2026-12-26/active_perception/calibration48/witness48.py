"""Leave-cohort-out relative HD evidence for actual changes from each query."""
from response48 import *
from context43 import LAB,BASE
from cache43 import read
import gzip,json
sys.path.insert(0,str(BASE/'full_agents'))
from jobs import verify,jobs,pilot

@lru_cache(None)
def recordings():
    raw,_=read(BASE/'cache')
    manifest=jobs()
    out={}
    for folder,rows in ((BASE/'specialists/cache',manifest[:216]),(BASE/'full_agents/cache',manifest[216:])):
        verify(folder,rows)
        for k in range(0,len(rows),24):
            batch=json.loads((folder/f'{k:05d}.json').read_bytes())
            for j,(ds,r) in enumerate(rows[k:k+24]):
                views=[raw[r['id']]['full']]
                for a in ('sign','road','terrain'):
                    ans=pilot.decode(a,r,batch['stages'][a]['raw'][j])
                    views.append(ans if ans is not None else (np.nan,np.nan))
                out[r['id']]=views
    assert len(out)==4000
    return out

@lru_cache(None)
def historical(ds):
    src='complete' if ds=='disjoint' else ds
    block=source(src)[0];data=recordings()
    with gzip.open(LAB/'.replay_cache/geo_research_dec26/replay.json.gz') as f:raw=json.load(f)
    source_rows=raw['yfcc26k' if src=='complete' else src]['rows']
    assert set(r['tie'] for r in source_rows)==set(block.tie)
    blocked={r['id'] for r in source_rows}
    rows=[]
    for name in sets[:2]:
        if name==src:continue
        b,p=source(name)
        lookup={r['tie']:r['id'] for r in raw[name]['rows']}
        ids=[lookup[t] for t in b.tie]
        valid=np.array([i in data and i not in blocked for i in ids])
        ok=valid&~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.group[ok],block.group).any() and not np.isin(b.tie[ok],block.tie).any()
        x=np.array([data[ids[i]] for i in b.i[ok]])
        z=np.stack([symbols(b,p,a,ok,'reply')[ok] for a in (1,2)],1)
        rows.append((context(name)[ok],z,p[ok],x,b.group[ok]))
    f,z,p,x,g=map(np.concatenate,zip(*rows))
    return f,z,p,x,g

@lru_cache(None)
def rewards(ds,mode):
    f,z,p,x,g=historical(ds)
    valid=np.isfinite(x[:,:,0])
    # Penalize shared guesses, use only donors' actual observations.
    dup=geo(x[:,:,None],x[:,None])<=25
    d=geo(x[:,:,None],p[:,None])
    weights=valid.astype(float)
    if mode=='solo':weights[:,1:]=0
    if mode=='clues':weights[:,0]=0
    if mode=='independent':
        # Repeated coordinates cannot supply multiple independent corrections.
        weights/=dup.sum(2).clip(1)
        _,ix,n=np.unique(np.nan_to_num(x).round(2).reshape(-1,2),axis=0,return_inverse=True,return_counts=True)
        weights/=np.sqrt(1+n[ix.ravel()].reshape(weights.shape)/(.005*len(g)))
    score=(d[...,None]<=RADII)@np.array([.1,.2,.4,.2,.1])
    val=(weights[:,:,None]*score).sum(1)/weights.sum(1,keepdims=True).clip(1)
    return val-val[:,:1]

@lru_cache(None)
def retrieve(ds):
    f,z,p,x,g=historical(ds)
    _,ix,n=np.unique(g,return_inverse=True,return_counts=True)
    wt=1/np.sqrt(n[ix.ravel()])
    d,idx=cKDTree(f).query(context(ds),k=min(128,len(f)))
    w=wt[idx]/(.1+d**2)
    return idx,w/w.sum(1,keepdims=True)

@lru_cache(None)
def posterior(ds,mode):
    f,z,p,x,g=historical(ds)
    r=rewards(ds,mode)
    idx,w=retrieve(ds)
    # Discount noisy bins with an effective sample size prior.
    result=[]
    for start in range(0,len(w),1024):
        sl=slice(start,start+1024)
        q=idx[sl];mass=w[sl]
        avg=(r[q]*mass[...,None]).sum(1)
        terms=[]
        for a in (1,2):
            bins=z[q,a-1]
            step=r[q,3]-r[q,a]
            local=np.stack([(mass*(bins==k)).sum(1) for k in range(8)],1)
            part=np.stack([(mass*(bins==k)*step).sum(1) for k in range(8)],1)
            follow=(part+(avg[:,3]-avg[:,a])[:,None]/8)/(local+1/8)
            terms.append(follow)
        result.append(np.column_stack([avg,*terms]))
    tab=np.vstack(result)
    return tab[:,:4],{1:tab[:,4:12],2:tab[:,12:20]}

def adapted(ds,w,mode='independent',how='all',scale=.1):
    avg,cond=posterior(ds,mode)
    s=w.tables
    one=s.one.copy();first={};later={};two=one.copy()
    for a in (1,2):
        inc=avg[:,a] if how in ('all','first') else np.zeros(len(avg))
        x=cond[a]
        if how=='center':x=x-(x*w.p[a]).sum(1,keepdims=True)
        if how=='first':x=np.zeros_like(x)
        one[:,a-1]+=scale*inc
        first[a]=w.first[a]+scale*inc[:,None]
        later[a]=s.later[a]+scale*x
    for a in (1,2):
        two[:,a-1]=lower(first[a]+np.maximum(later[a],0),w.p[a],.1)-np.maximum(one[:,2-a],0.)
    return NS(**(vars(w)|dict(first=first,tables=NS(one=one,two=two,later=later))))

def screen(ds):
    b,p=source(ds);w=inputs48(ds);t=evaluation(ds)[0];m=solve(ds,w)
    print(ds,len(historical(ds)[0]),flush=True)
    for mode in ('solo','clues','independent'):
        for method in ('all','first','center','later'):
            c=adapted(ds,w,mode,method)
            q=solve(ds,c)
            d=t[q,b.i]-t[m,b.i]
            print(mode,method,sum(q!=m),d.sum(0),d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
