"""Partial feedback and strong, schedule-matched controls. No answer is available before purchase."""
from coarse53 import gates53
from validate53 import *

def partial(ds,seed,kind='wideentropy'):
    w=inputs48(ds,seed);c=adapted53(ds,seed,'missing')
    s=mix53(w,c,'pessimistic');b=source(ds)[0]
    v0=s.tables.one[:,1];l0=s.tables.later[1]
    eps=max(2*estimate(ds,s.pilot,'lower')-1,0)**2
    v,l=update52(ds,s,'local')
    v=v0+eps*(v-v0);l=l0+eps*(l-l0)
    p=s.p[1];h=s.first[1];g=bins52(ds,'repair');cap=quotas(ds,K)
    alone=lower(h,p,.1)
    prior=lower(h+l,p,.1)-alone
    prior0=lower(h+l0,p,.1)-alone
    flex=lower(h+np.maximum(l,0),p,.1)-np.maximum(v,0)
    pre=alone+np.maximum(prior,0)-np.maximum(v,0)
    def apply(score,policy):
        n=top(score,~s.pilot,b,cap[0])
        base=v0.copy();r=v.copy()
        if policy=='commit':
            r[n]=prior[n];base[n]=prior0[n]
        elif policy!='static':
            z=event_n(b,n)[n]
            f=1 if policy=='full' else dict(gates53(ds,n))[policy]
            r[n]=prior[n]+f*(l[b.i[n],z]-prior[n])
            base[n]=prior0[n]+f*(l0[b.i[n],z]-prior0[n])
        orig=top(base,~s.pilot,b,cap[1]-int(s.pilot.sum()))
        vm=s.pilot.copy()
        for a in range(2):
            sel=(g==a)&~s.pilot
            vm|=top(r,sel,b,int((orig&sel).sum()))
        m=n.astype(np.int8)+2*vm.astype(np.int8)
        assert np.all(m[s.pilot]>=2) and budget(m)==cap
        return m
    r=dict(plan=apply(flex,kind),myopic=apply(alone,kind),adv=apply(alone-np.maximum(v,0),kind),
           static=apply(alone,'static'),fixed=apply(flex,'commit'),commit=apply(pre,'commit'),
           preReply=apply(pre,kind),v53=apply(flex,'full'),v51=route(ds,w,K)['plan'])
    np.testing.assert_array_equal(r['v53'],allocate(ds,s)['plan'])
    return r
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    for ds in sys.argv[1:] or ('yfcc4k','im2gps3k','disjoint','complete'):
        validate(ds,range(1800,1848),partial)
