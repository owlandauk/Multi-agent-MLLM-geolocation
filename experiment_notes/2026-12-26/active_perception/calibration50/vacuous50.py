"""Recompute the live gain model treating absent coordinates as vacuous opinions."""
from decoder50 import *
from evidence7 import popularity,opinion,combine as yager
from candidate_stop37 import initial
from opportunities50 import control
from paired48 import quantify

@lru_cache(None)
def live(ds,mode,sl=True,dst=True):
    b=source(ds)[0];x=initial(b);f=controls(ds)
    d=x.D[x.i,x.a,:6];g=x.D[x.i,x.a,6]
    ok=np.isfinite(b.P[:,:7,0]);direct=ok[:,:6];anchor=ok[b.i,b.a]
    valid=direct&anchor[:,None]
    vg=ok[:,6]&anchor
    text=b.spec[:,6]&b.text[:,6]
    w=(1-popularity(x.co)[:,:6])*(.5+.5*x.text[:,:6])
    wn=1.+text
    if mode!='legacy':
        w=w*valid;wn=wn*vg
    if mode in ('correlated','all'):
        duplicates=(x.D[:,:6,:6]<=25).sum(2).clip(1)
        w=w/np.sqrt(duplicates)
        # G matching a coordinate cluster is not fully independent.
        wn=wn/np.sqrt(1+(x.D[:,:6,6]<=25).sum(1))
    u=opinion((w/(1+(d/750)**2)).sum(1),w.sum(1),sl)
    v=opinion(wn/(1+(g/750)**2),wn,sl)
    conf=yager(u,v,dst)
    conflict=u[0]*v[1]+u[1]*v[0]
    count=valid.sum(1)
    def rate(radius):
        k=(d<=radius).sum(1)
        if mode in ('all','observed'):
            # Retain two pseudo-observations only where a draw is missing.
            prior=(count<6).astype(int)
            return (k+prior)/(count+2*prior)
        return k/6
    tight,city,region,near,wide=[rate(r) for r in RADII]
    repair=(city+.5*region)/1.5*(.5+.5/(1+(g/200)**2))*(1-.5*tight)
    local=repair[:,None]*[0,0,1,1,.25,.25,0,0]
    regional=(conflict+1-wide)[:,None]*[0,0,.1,.5,.5,.25,.1,0]
    risk=(conf*(1-.5*near))[:,None]*[0,0,0,0,.5,.25,1,1]
    expected=(f.p*local).sum(1)+.25*((f.p*regional).sum(1)-(f.p*risk).sum(1))
    n0=1/(1+(2000/np.maximum(g,1))**2)+.25*(1-wide)*(~text)
    if mode in ('noG','all'):
        # Resolve lack of G by backoff to the initial cohort's valid gap prior.
        n0=np.where(vg,n0,np.mean(n0[vg]))
    nn=n0[:,None]*[1,1,.25,.5,.5,1,1,1]
    return NS(**(vars(f)|dict(local=expected,near=near,tight=tight,n0=n0,nn=nn)))

def construct(ds,seed,mode,sl=True,dst=True):
    b=source(ds)[0]
    paid=sample(ds,seed,mode='all')
    rate=estimate(ds,paid,'lower')
    f=live(ds,mode,sl,dst)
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
    c=adjust43(ds,c)
    return policy(ds,c,scale=.05*max(2*rate-1,0)**2,direction=1,center=True)

def screen(ds):
    masks={k:solve(ds,construct(ds,None,k)) for k in ('legacy','opinions','observed','noG','correlated','all')}
    m=solve(ds,plan(ds));np.testing.assert_array_equal(m,masks['legacy'])
    b=source(ds)[0];h=table50(ds)[0]
    for k,t in masks.items():
        d=h[t,b.i]-h[m,b.i]
        print(ds,k,'diff',sum(t!=m),'net',d.sum(0),d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
