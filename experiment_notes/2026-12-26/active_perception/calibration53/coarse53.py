"""Restrict departures from the open-loop plan to replies that reveal cross-region risk."""
from constrained53 import *

def gates53(ds,n):
    b=source(ds)[0];i=b.i[n]
    valid=np.isfinite(b.P[i,9:]).all(2)
    d=b.D[i,9:,b.a[i]]
    g=b.D[i,9:,6]
    for name,r in [('region',750),('wide',2500)]:
        cnt=valid.sum(1)
        x=((d<=r)&valid).sum(1)
        y=((g<=r)&valid).sum(1)
        yield name+'dispute',(2*x<=cnt)&(cnt>0)
        yield name+'novel',(2*np.maximum(x,y)<=cnt)&(cnt>0)
        yield name+'credible',(2*np.maximum(x,y)>cnt)
        yield name+'entropy',1.-np.maximum(x,y)/cnt.clip(1)

def policies(ds,seed):
    w=inputs48(ds,seed);c=adapted53(ds,seed,'missing')
    s=mix53(w,c,'pessimistic');b=source(ds)[0]
    v0=s.tables.one[:,1];l0=s.tables.later[1]
    eps=max(2*estimate(ds,s.pilot,'lower')-1,0)**2
    v,l=update52(ds,s,'local')
    v=v0+eps*(v-v0);l=l0+eps*(l-l0)
    p=s.p[1];h=s.first[1]
    a=allocate(ds,s)['plan']
    g=bins52(ds,'repair')
    n=(a%2)>0
    z=event_n(b,n)[n]
    prior=(lower(h+l,p,.1)-lower(h,p,.1))[n]
    prior0=(lower(h+l0,p,.1)-lower(h,p,.1))[n]
    fresh=l[b.i[n],z];fresh0=l0[b.i[n],z]
    cap=quotas(ds,K)
    def apply(conf):
        r=v.copy();r0=v0.copy()
        r[n]=prior+conf*(fresh-prior)
        r0[n]=prior0+conf*(fresh0-prior0)
        orig=top(r0,~s.pilot,b,cap[1]-int(s.pilot.sum()))
        out=s.pilot.copy()
        for tag in [0,1]:
            sel=(g==tag)&~s.pilot
            out|=top(r,sel,b,int((orig&sel).sum()))
        m=n.astype(np.int8)+2*out.astype(np.int8)
        assert np.all(m[s.pilot]>=2) and budget(m)==cap
        return m
    np.testing.assert_array_equal(a,apply(1))
    return dict(plan=a,commit=apply(0),**{k:apply(t) for k,t in gates53(ds,n)})

def scan(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1206):
        a=policies(ds,seed)
        for k,r in a.items():
            out.setdefault(k,[]).append(np.r_[(r==3).sum(),(t[r,b.i]-t[a['plan'],b.i]).sum(0)])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1).tolist(),flush=True)
if __name__=='__main__':
    for ds in ('im2gps3k','yfcc4k','complete','disjoint'):scan(ds)
