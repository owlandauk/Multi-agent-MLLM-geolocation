"""Constrain address reranking to preserve the regional repair budget."""
from refine52 import *

@lru_cache(None)
def bins52(ds,kind):
    b=source(ds)[0];g=modes(b)
    if kind=='cross':
        return (b.D[b.i,b.a,6]>750).astype(int)
    if kind=='scale':
        return np.select([g<=2,g==3,g==4],[0,1,2],3)
    if kind=='repair':
        return ((g>=4)|(b.D[b.i,b.a,6]>750)).astype(int)
    return g*0

def allocate(ds,w,kind='repair',variant='local',gate=True,k=K):
    # Retain exact quotas for the two strata, defined solely by initial support.
    b=source(ds)[0];cap=quotas(ds,k);g=bins52(ds,kind)
    v0=w.tables.one[:,1];l0=w.tables.later[1]
    eps=max(2*estimate(ds,w.pilot,'lower')-1,0)**2 if gate else 1.
    v,l=update52(ds,w,variant)
    v=v0+eps*(v-v0);l=l0+eps*(l-l0)
    def apply(score,feedback=True):
        n=top(score,~w.pilot,b,cap[0])
        base=v0.copy();r=v.copy()
        if feedback:
            ev=event_n(b,n)[n]
            r[n]=l[b.i[n],ev];base[n]=l0[b.i[n],ev]
        orig=top(base,~w.pilot,b,cap[1]-int(w.pilot.sum()))
        vm=w.pilot.copy()
        for a in np.unique(g):
            sel=(g==a)&~w.pilot
            vm|=top(r,sel,b,int((orig&sel).sum()))
        m=n.astype(np.int8)+2*vm.astype(np.int8)
        assert budget(m)==cap and (m[w.pilot]>=2).all()
        return m
    n=w.tables.one[:,0]
    q=lower(w.first[1]+np.maximum(0,l),w.p[1],.1)-np.maximum(v,0)
    return dict(plan=apply(q),myopic=apply(n),adv=apply(n-np.maximum(v,0)),
                static=apply(n,False),fixed=apply(q,False))

def test2(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1206):
        w=inputs48(ds,seed);old=route(ds,w,K)['plan']
        for tag in ['none','cross','scale','repair']:
            m=allocate(ds,w,tag)
            h=t[m['plan'],b.i]
            out.setdefault(tag,[]).append(np.r_[sum(old!=m['plan']),(h-t[old,b.i]).sum(0),
                 [(h-t[m[x],b.i]).sum() for x in ('myopic','adv','static','fixed')]])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1),flush=True)
if __name__=='__main__':
    for ds in sets:test2(ds)
