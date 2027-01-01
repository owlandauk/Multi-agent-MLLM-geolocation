"""Price of the option to see N before committing to V, with fixed quotas."""
from validate53 import *

def option53(ds,seed):
    w=inputs48(ds,seed);c=adapted53(ds,seed,'missing')
    s=mix53(w,c,'pessimistic')
    b=source(ds)[0];cap=quotas(ds,K);g=bins52(ds,'repair')
    v0=s.tables.one[:,1];l0=s.tables.later[1]
    eps=max(2*estimate(ds,s.pilot,'lower')-1,0)**2
    v,l=update52(ds,s,'local')
    v=v0+eps*(v-v0);l=l0+eps*(l-l0)
    p=s.p[1];h=s.first[1]
    # Commitment value: choose between N and N+V before seeing N.
    alone=lower(h,p,.1)
    both=lower(h+l,p,.1)
    commit=np.maximum(alone,both)-np.maximum(v,0)
    flex=lower(h+np.maximum(0,l),p,.1)-np.maximum(v,0)
    np.testing.assert_allclose(s.tables.one[:,0],alone,atol=1.e-10)
    assert np.min(flex-commit)>=-1.e-10
    def apply(score,reply):
        n=top(score,~s.pilot,b,cap[0])
        base=v0.copy();r=v.copy()
        if reply:
            ev=event_n(b,n)[n]
            r[n]=l[b.i[n],ev];base[n]=l0[b.i[n],ev]
        else:
            r[n]=(both-alone)[n]
            base[n]=(lower(h+l0,p,.1)-alone)[n]
        orig=top(base,~s.pilot,b,cap[1]-int(s.pilot.sum()))
        vm=s.pilot.copy()
        for a in range(2):
            sel=(g==a)&~s.pilot
            vm|=top(r,sel,b,int((orig&sel).sum()))
        m=n.astype(np.int8)+2*vm.astype(np.int8)
        assert budget(m)==cap and (m[s.pilot]>=2).all()
        return m
    r=allocate(ds,s)
    np.testing.assert_array_equal(r['plan'],apply(flex,True))
    r.update(commit=apply(commit,False),flexOnly=apply(flex,False),commitReply=apply(commit,True))
    return r
def analyze(ds,seeds=range(1700,1748)):
    arms=[option53(ds,seed) for seed in seeds]
    t=table50(ds)[0];b=source(ds)[0];y=[{k:t[m,b.i] for k,m in a.items()} for a in arms]
    for key in ['commit','flexOnly','commitReply','adv','myopic']:
        d=np.stack([h['plan']-h[key] for h in y]);s=d.mean(0)
        ci=bootstrap({'plan':s,'r':0*s},b.group,['r'],reps=8000)[:,0] if s.any() else np.zeros((1,5))
        diff=np.mean([[(a['plan']%2!=a[key]%2).sum(),((a['plan']>=2)!=(a[key]>=2)).sum()] for a in arms],0)
        print(ds,key,'swaps',diff.round(2),'WTL',[int((np.sign(d.sum((1,2)))==z).sum()) for z in [1,0,-1]],
             'net',s.sum(0).round(2),'CI',np.percentile(ci.sum(1),[2.5,97.5]).round(1),
             'nphot',len(np.unique(b.group[s.any(1)])),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','disjoint','complete'):analyze(ds)
