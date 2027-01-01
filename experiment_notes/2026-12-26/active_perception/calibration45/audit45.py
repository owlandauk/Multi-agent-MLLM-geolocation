"""Audit matched costs, paired score residuals, and conditional Oracle gaps."""
from check import *
def poison():
    ds='disjoint';b=source(ds)[0];m,p=freeze(ds)
    u=solve(ds,policy(ds,components(ds),direction=1,center=True))
    ref=decisions(ds,u)
    fields=['P','D','text','conf','spec','street','H','co','gt','med','hit','ref','seven']
    keep={k:getattr(b,k) for k in fields}
    try:
        for k,x in keep.items():setattr(b,k,x.copy())
        b.gt[:]=np.nan
        for k in ['hit','med','ref','seven']:getattr(b,k)[:]=0
        b.street[u<2]=False;b.H[u<2]=0;b.conf[u<2]=0
        for sel,j in [(u<2,7),(u%2==0,slice(9,None))]:
            b.P[sel,j]=0.
            b.co[sel,j]=0
            b.D[sel,j,:]=0.
            b.D[sel,:,j]=0.
            b.spec[sel,j]=True
            b.text[sel,j]=True
        # Derive fresh initial views; controller may reveal only paid symbols.
        import robust42
        robust42.inputs.cache_clear()
        t=solve(ds,policy(ds,components(ds),direction=1,center=True))
        np.testing.assert_array_equal(t,u)
        for k,v in decisions(ds,t).items():np.testing.assert_array_equal(v,ref[k])
    finally:
        for k,x in keep.items():setattr(b,k,x)
        robust42.inputs.cache_clear()
    print('masked observations, labels, references: OK',flush=True)

def check(ds):
    b=source(ds)[0]
    m,p=freeze(ds)
    s=state(ds,m)
    x=context45(ds,s)
    tr=relation(ds,s,x)
    rel=combine(tr)
    k=choose(s,x,tr)
    alt=rank(ds,s,fuse(opinions(s)))[0]
    prob=project(ds,fuse(opinions(s)))
    # Fixed pair panel: each distinct 25-km alternative receives one vote per
    # local cluster, each image has total weight one. No score-selected samples.
    valid=s.valid&(s.gap>25)
    dup=np.zeros_like(valid,dtype=float)
    for start in range(0,len(b.i),512):
        sl=slice(start,start+512)
        pairs=geo(s.q[sl,:,None],s.q[sl,None])
        dup[sl]=((pairs<=25)&valid[sl,None]).sum(2)
    wt=valid/dup.clip(1)
    wt/=wt.sum(1,keepdims=True).clip(1)
    scores={'abs':prob-prob[:,:1],'relative':rel.diff,'noCorr':combine(relation(ds,s,x,False)).diff,
            'noSL':combine(tr,False).diff,'noDST':combine(tr,True,False).diff}
    gt=load(ds)[0].gt
    hit=(geo(s.q,gt[:,None])[:,:,None]<=RADII).astype(np.int8)
    np.testing.assert_array_equal(hit[:,0],hits(ds,p))
    v44=hits(ds,alt);new=hit[b.i,k];gap=hit.max(1)-v44
    print(ds,'fixed 200 oracle',hit[:,:,2].max(1).sum(),'v44',v44[:,2].sum(),'new',new[:,2].sum(),
          'changes',np.sum(k!=0),'fixed 200 net/gap',(new-v44)[:,2].sum(),gap[:,2].sum())
    target=hit-hit[:,:1]
    for key,q in scores.items():
        err=(((target-q)**2)*wt[:,:,None]).sum((0,1))/wt.sum()
        signed=((target*q>0)*wt[:,:,None]).sum((0,1))/((target!=0)*wt[:,:,None]).sum((0,1))
        print(key,'MSE',err.mean().round(5),'200',err[2].round(5),'direction',signed[2].round(4),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    poison()
    for ds in sets:check(ds)
