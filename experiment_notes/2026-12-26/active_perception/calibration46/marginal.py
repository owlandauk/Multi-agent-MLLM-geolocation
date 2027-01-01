"""Estimate address reliability among marginally useful queries, without labels."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'calibration45'))
from pilot import (components, reprice, policy, source, CAP, controls, priors, NS, np, lru_cache,
                   world42, adjust43, augment, robust, PRICES, buy, sets, solve, candidate, bootstrap,
                   load, replay, budget, controls42, freeze, cost, tables, hits, decisions)
from functools import partial
from scipy.special import betaincinv

@lru_cache(None)
def cohort(ds):
    b=source(ds)[0]
    prior=reprice(components(ds,(0.,None)),np.zeros(2))
    # No pilot and no target responses in this initial ranking.
    u=prior.tables.two[:,1]-np.maximum(0.,prior.tables.two[:,0])
    count=CAP[ds][1]
    central=buy(b,u,count//2)
    boundary=buy(b,u,count)&~central
    return central,boundary

def sample(ds,seed,frac=.025,mode='margin'):
    b=source(ds)[0]
    central,boundary=cohort(ds)
    rng=np.random.default_rng(seed)
    priority=np.zeros(len(b.i)) if seed is None else rng.random(len(b.i))
    count=round(len(b.i)*frac)
    if mode=='margin':priority+=2*boundary
    if mode=='core':priority+=2*central
    if mode=='all':priority+=2*(central|boundary)
    if mode not in ('margin','core','all','random'):raise KeyError(mode)
    pilot=buy(b,priority,count)
    return pilot

def estimate(ds,paid,kind):
    b=source(ds)[0]
    k=int(b.spec[paid,7].sum());n=int(paid.sum())
    if kind=='mean':return (1+k)/(2+n)
    if kind=='lower':return betaincinv(1+k,1+n-k,.05)
    if kind=='robust':
        # Lower credit for extrapolating specificity when failure is plausible.
        return .5+.5*max(0,2*(1+k)/(2+n)-1)**2
    raise KeyError(kind)

def initial_model(ds,paid,rate,sl=True,dst=True):
    from robust42 import ablate
    b=source(ds)[0];f=controls(ds) if sl and dst else ablate(b,priors(ds)[0],sl,dst)
    region=max(2*rate-1,0)**2*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*region
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+region[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(priors(ds)[1]*after).sum(1))-.15*f.tight
    after=np.column_stack([after-.15*f.tight[:,None],before])
    w=world42(ds);chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(w.law[w.index[ids]],f,before,after,ids,.5,.5,.5)
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=paid,first=merge('first'),
         p={a:w.law[...,0].sum(3-a)[w.index] for a in (1,2)})
    return adjust43(ds,c)

def planner(ds,seed=None,mode='margin',kind='mean',frac=.025,method='plain'):
    paid=sample(ds,seed,frac,mode)
    rate=estimate(ds,paid,kind)
    c=initial_model(ds,paid,rate)
    if method=='plain':return reprice(c,np.zeros(2))
    if method=='center':return policy(ds,c,direction=1,center=True)
    if method=='later':return policy(ds,c,direction=1)
    raise KeyError(method)

def pilot_check():
    ds='disjoint';b=source(ds)[0]
    tab=tables(ds);refs=load(ds)[3];out={}
    for seed in range(300,348):
        paid={}
        for mode,kind in [('margin','mean'),('margin','lower'),('all','lower'),('random','mean')]:
            for method in ('plain','center'):
                c=planner(ds,seed,mode,kind,method=method)
                m=solve(ds,c)
                assert np.all(m[c.pilot]>=2)
                paid[mode,kind,method]=m
        base=solve(ds,candidate(ds,seed))
        h={'plan':tab['v44'][base,b.i],'v43':tab['old'][base,b.i],'fixed':tab['new'][base,b.i]}
        h.update({k:tab['new'][m,b.i] for k,m in paid.items()})
        keys=list(h)
        h.update(five=refs['five'],eight=refs['eight'])
        z=bootstrap(h,b.group,keys+['five','eight'])
        for j,k in enumerate(keys):
            joint=(z[:,-2:]>z[:,j:j+1]).all((1,2)).mean()
            out.setdefault(k,[]).append([joint,*(h[k]-h['plan']).sum(0)])
    for k,data in out.items():
        a=np.array(data)
        print(k,'over80',sum(a[:,0]>.8),'min med max',np.percentile(a[:,0],[0,50,100]).round(4),'avg',a[:,1:].mean(0).round(2))
if __name__=='__main__':pilot_check()
