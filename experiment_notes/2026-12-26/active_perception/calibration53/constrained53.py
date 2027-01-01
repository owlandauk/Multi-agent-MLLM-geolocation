"""Reallocate V within the N-first cohort without stealing other V slots."""
from option_value53 import *

def adjusted(ds,seed):
    w=inputs48(ds,seed);c=adapted53(ds,seed,'missing')
    s=mix53(w,c,'pessimistic');b=source(ds)[0]
    v0=s.tables.one[:,1];l0=s.tables.later[1]
    eps=max(2*estimate(ds,s.pilot,'lower')-1,0)**2
    v,l=update52(ds,s,'local')
    v=v0+eps*(v-v0);l=l0+eps*(l-l0)
    p=s.p[1];h=s.first[1]
    r=allocate(ds,s)
    g=bins52(ds,'repair')
    n=(r['plan']%2)>0
    z=event_n(b,n)[n]
    prior=v.copy();prior[n]=(lower(h+l,p,.1)-lower(h,p,.1))[n]
    current=v.copy();current[n]=l[b.i[n],z]
    def allocate_to(score,cohort,ref):
        out=s.pilot.copy()
        for tag in np.unique(cohort):
            sel=(cohort==tag)&~s.pilot
            out|=top(score,sel,b,int((sel&ref).sum()))
        m=n.astype(np.int8)+2*out.astype(np.int8)
        assert np.all(m[s.pilot]>=2) and budget(m)==quotas(ds,K)
        return m
    standing=v0.copy();standing[n]=(lower(h+l0,p,.1)-lower(h,p,.1))[n]
    cap=quotas(ds,K)
    original=top(standing,~s.pilot,b,cap[1]-int(s.pilot.sum()))
    start=allocate_to(prior,g,original)
    after=r['plan']
    out=dict(plan=after,commit=start)
    for k,lim in [('inside',n),('strata',g),('both',2*g+n)]:
        out[k]=allocate_to(current,lim,start>=2)
        out['reverse'+k]=allocate_to(prior,lim,after>=2)
    return out

def screen(ds):
    b=source(ds)[0];t=table50(ds)[0];out={}
    for seed in range(1200,1206):
        a=adjusted(ds,seed)
        for k,r in a.items():
            out.setdefault(k,[]).append(np.r_[(r==3).sum(),(t[r,b.i]-t[a['plan'],b.i]).sum(0)])
    for tag,a in out.items():print(ds,tag,np.mean(a,0).round(1).tolist(),flush=True)
if __name__=='__main__':
    for ds in sets:screen(ds)
