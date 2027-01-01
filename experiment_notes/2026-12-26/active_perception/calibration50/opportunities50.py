"""First-stage ablation using only signals visible before N or V."""
from domain50 import *
from v37_data import access37,visible
from robust42 import lower
from candidate_stop37 import event_n

@lru_cache(None)
def cues(ds):
    b=source(ds)[0];empty=np.zeros(len(b.i),bool)
    lex=access37(ds,b,visible(b,empty,empty))
    direct=b.P[:,:6]
    tag=b.text[:,:6]&np.isfinite(direct[:,:,0])
    active=np.isfinite(direct[:,:,0])
    sep=geo(direct,lex.places[:,:6])
    across=lex.pos[:,:6]<.5
    gap=distance(direct)
    # Candidate mobility is high when location, country, and claimed city are inconsistent.
    disagree=tag&((sep>25)|across)
    implausible=(gap>25)&active
    score=tag*(across.astype(float)+np.nan_to_num(1-1/(1+(sep/200)**2))+gap.clip(0,100)/100)/3.
    score=np.nan_to_num(score)
    near=b.D[b.i,b.a,:6]<=200
    supported=np.where(near,score,0.).sum(1)/near.sum(1).clip(1)
    return dict(weak=score[b.i,b.a],broad=score.mean(1),common=supported,
        remote=(implausible&tag).mean(1),split=disagree.mean(1))

def control(ds,w,q,after):
    b=source(ds)[0];v=w.pilot
    n=take(q,~v,b.tie,CAP[ds][0]).astype(bool)
    i=b.i[n];z=event_n(b,n)[n]
    priority=w.tables.one[:,1].copy()
    priority[n]=after[i,z]
    m=n+2*(v|take(priority,~v,b.tie,CAP[ds][1]-int(v.sum())).astype(bool))
    assert budget(m)==CAP[ds] and np.all(m[v]>=2)
    return m

def screen(ds):
    w=inputs48(ds);b=source(ds)[0]
    m=solve(ds,w)
    result={}
    for k,s in cues(ds).items():
        # Prior value of 5% chance of one extra scale hit, gated by weighted disagreement.
        for mode in ('N','V','either'):
            n=.01*s*(mode!='V');v=.01*s*(mode!='N')
            after=w.tables.later[1]+(.01*s-n)[:,None]
            q=lower(w.first[1]+n[:,None]+np.maximum(0,after),w.p[1],.1)-np.maximum(0,w.tables.one[:,1]+v)
            alt=NS(**(vars(w)|dict(tables=NS(one=w.tables.one+np.column_stack([n,v])))))
            result[k,mode]=control(ds,alt,q,after)
    y=evaluation(ds)[0];base=y[m,b.i]
    return {k:np.r_[sum(t!=m),(y[t,b.i]-base).sum(0)] for k,t in result.items()}
if __name__=='__main__':
    data=[screen(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
