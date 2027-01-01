"""Estimate specificity from planned V queries instead of forcing uniform purchases."""
from check import *
from pilot43 import controls,priors,world42,augment,robust,buy,adjust43

@lru_cache(None)
def priority(ds):
    c=components(ds,(0.,None));w=reprice(c,np.zeros(2))
    b=source(ds)[0]
    # Restrict pilot to high-priority V queries using only the initial observations.
    value=w.tables.two[:,1]-np.maximum(0.,w.tables.two[:,0])
    return buy(b,value,CAP[ds][1]//2)

def pilot(ds,seed=None):
    b=source(ds)[0];f=controls(ds)
    top=priority(ds)
    size=round(.025*len(b.i))
    order=np.zeros(len(b.i)) if seed is None else np.random.default_rng(seed).random(len(b.i))
    paid=buy(b,order+2*top,size)
    assert np.all(top[paid])
    # Historical specificity plus correction for the pilot's response mix.
    # This transfer assumes the residual is similar outside the pilot stratum.
    expected=1-f.p[:,0]
    residual=(b.spec[paid,7]-expected[paid]).sum()/(size+24)
    rate=np.clip(expected.mean()+residual,0.,1.)
    region=max(2*rate-1,0)**2*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*region
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+region[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(priors(ds)[1]*after).sum(1))-.15*f.tight
    after=np.column_stack([after-.15*f.tight[:,None],before])
    w=world42(ds)
    chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(w.law[w.index[ids]],f,before,after,ids,.5,.5,.5)
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=paid,first=merge('first'),
         p={a:w.law[...,0].sum(3-a)[w.index] for a in (1,2)})
    return adjust43(ds,c)

def test():
    ds='disjoint';b=source(ds)[0]
    t=tables(ds);refs=load(ds)[3];out=[]
    for seed in range(200,248):
        c=pilot(ds,seed)
        m=solve(ds,policy(ds,c,direction=1,center=True))
        plain=solve(ds,reprice(c,np.zeros(2)))
        prior=solve(ds,candidate(ds,seed))
        h={'plan':t['new'][m,b.i],'v44':t['v44'][prior,b.i],'fixed':t['new'][prior,b.i],
            'plain':t['new'][plain,b.i],'five':refs['five'],'eight':refs['eight']}
        keys=['plan','v44','fixed','plain']
        draws=bootstrap(h,b.group,keys+['five','eight'])
        out.append([[(draws[:,-2:]>draws[:,j:j+1]).all((1,2)).mean(),*(h[k]-h['v44']).sum(0)] for j,k in enumerate(keys)])
    for k,row in zip(keys,np.array(out).transpose(1,0,2)):
        print(k,'over80',sum(row[:,0]>.8),np.percentile(row[:,0],[0,50,100]),'delta',row[:,1:].mean(0))
if __name__=='__main__':test()
