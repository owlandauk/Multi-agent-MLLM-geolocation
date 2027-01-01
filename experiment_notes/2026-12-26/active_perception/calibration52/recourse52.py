"""Model whether a name reply warrants reallocating address slots.
Keep static value when the names reinforce a known hypothesis; switch to
conditional values for unresolved votes. The law of this gate precedes N.
"""
from strata52 import *

def gated(ds,w,mode):
    v,l=update52(ds,w,'local')
    # Transfer only if two reliable observations are more likely than a
    # specific/unspecific pair (odds above two to one at the lower bound).
    p=estimate(ds,w.pilot,'lower')
    g=max(2*p-1,0)**2 if p*p>2*p*(1-p) else 0.
    v0=w.tables.one[:,1];l0=w.tables.later[1]
    l=l0+g*(l-l0);v=v0+g*(v-v0)
    # The first four symbols indicate majority agreement within 750 km.
    resolved=np.arange(8)<4
    if mode=='stable':
        l=np.where(resolved,v[:,None],l)
    if mode=='capped':
        l=np.where(resolved,np.minimum(l,v[:,None]),l)
    if mode=='novel':
        l=np.where(np.arange(8)<3,v[:,None],l)
    return v,l,g

def routes52(ds,w,mode,k=K):
    b=source(ds)[0];cap=quotas(ds,k)
    v,l,g=gated(ds,w,mode)
    group=bins52(ds,'repair')
    v0=w.tables.one[:,1];l0=w.tables.later[1]
    if mode=='stable':l0=np.where(np.arange(8)<4,v0[:,None],l0)
    if mode=='capped':l0=np.where(np.arange(8)<4,np.minimum(l0,v0[:,None]),l0)
    if mode=='novel':l0=np.where(np.arange(8)<3,v0[:,None],l0)
    def apply(score,feedback=True):
        n=top(score,~w.pilot,b,cap[0])
        base=v0.copy();r=v.copy()
        if feedback:
            ev=event_n(b,n)[n]
            r[n]=l[b.i[n],ev];base[n]=l0[b.i[n],ev]
        orig=top(base,~w.pilot,b,cap[1]-int(w.pilot.sum()))
        vm=w.pilot.copy()
        for a in range(2):
            sel=(group==a)&~w.pilot
            vm|=top(r,sel,b,int((orig&sel).sum()))
        m=n.astype(np.int8)+2*vm.astype(np.int8)
        assert budget(m)==cap and (m[w.pilot]>=2).all()
        return m
    n=w.tables.one[:,0]
    q=lower(w.first[1]+np.maximum(0,l),w.p[1],.1)-np.maximum(v,0)
    return dict(plan=apply(q),myopic=apply(n),adv=apply(n-np.maximum(v,0)),
                static=apply(n,False),fixed=apply(q,False))

def screen(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1208):
        w=inputs48(ds,seed);old=route(ds,w,K)['plan']
        for tag in ['prior','stable','capped','novel']:
            m=routes52(ds,w,tag)
            h=t[m['plan'],b.i]
            out.setdefault(tag,[]).append(np.r_[sum(old!=m['plan']),(h-t[old,b.i]).sum(0),
                 [(h-t[m[x],b.i]).sum() for x in ('myopic','adv','static','fixed')]])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
