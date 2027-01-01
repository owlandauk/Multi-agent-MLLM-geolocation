"""Factorial contrasts conditional on the fixed replay cohorts."""
from compare import *
from model import x_value
from itertools import product

def belief_pair(e,wc,wg):
    ok=e.d<1e5
    ok[np.arange(len(ok)),e.medoid]=False
    valid=(e.city&(e.g<1e5))[:,None]
    nc=ok.sum(1,keepdims=True)
    yc=(kernel(e.d)*ok[...,None]).sum(1)
    g=kernel(e.g)*valid
    def opinion(y,n,w):
        dem=np.where(n>0,n+w,1.)
        a,b=y/dem,(n-y)/dem
        return a,b,1-a-b
    a,b,u=opinion(yc,nc,wc)
    c,d,v=opinion(g,valid.astype(int),wg)
    k=a*d+b*c
    U=u*v+k
    f=np.maximum.accumulate(np.clip(a*c+a*v+u*c+U*np.array([.25,.5,.75]),0,1),axis=1)
    p=np.diff(np.column_stack([np.zeros(len(f)),f,np.ones(len(f))]),axis=1)
    return p,U

def state(b,sl,dst,plan,forecast=SELECT,light=False):
    # The earlier ablations changed one switch at a time. Allow all combinations.
    e=first_record(b)
    c=dict(forecast,feedback='full' if plan else 'off')
    s=prepare_stage(e,c['model'],c['channel'],c['mix'],'full' if sl else 'no_sl')
    if light and sl and dst:
        s['p'],s['u']=belief_pair(e,0.,1.)
    if dst:
        u=s['u'].mean(1)
    else:
        mask=e.d<1e5
        mask[np.arange(len(mask)),e.medoid]=False
        valid=(e.city&(e.g<1e5))[:,None]
        base=np.arange(1,4)/4
        def pool(y,n,w):
            w=w if sl else 0
            scale=np.maximum(1,n+w)
            u=1.-n/scale
            return y/scale+u*base,u
        a,ua=pool((kernel(e.d)*mask[...,None]).sum(1),mask.sum(1,keepdims=True),0 if light else 2)
        g,ug=pool(kernel(e.g)*valid,valid.astype(int),1 if light else 2)
        cdf=(a+g)/2
        u=((ua+ug)/2).ravel()
        s['p']=np.diff(np.column_stack([np.zeros(len(u)),cdf,np.ones(len(u))]),axis=1)
    p=s['p']
    pv,after=cond(p,s['lv'])
    s['post']=after
    q=risk(p)-(pv*risk(after)).sum(1)+.2*p[:,0]*s['lv'][:,0,0]
    if plan:
        future=np.maximum(0,x_value(after,s['lx'][:,None,:,:])-.003)
        future[:,0]=0
        q=q+(pv*future).sum(1)-np.maximum(0,x_value(p,s['lx'])-.003)
    return c,(e,s,q+c['wv']*u)

def analyze(ds):
    b=data(ds)
    routes={}
    table=[]
    checks={(1,1,1):'selected',(0,1,1):'no_SL',(1,0,1):'no_DST',(1,1,0):'no_planning'}
    for switches in product((0,1),repeat=3):
        c,cache=state(b,*switches)
        rt=run(b,QUOTAS[ds],c,cache=cache)
        if switches in checks:
            target=route4(ds,b,controls()[checks[switches]])
            assert all(np.array_equal(a,z) for a,z in zip(target[:3],rt[:3]))
        routes[switches]=hits(b,*rt).astype(int)
        table.append(row(ds,b,''.join(map(str,switches)),rt))
    return table,contrasts(ds,b,routes)

def contrasts(ds,b,routes):
    effects=[]
    names=['SL','DST','planning']
    for active in product((0,1),repeat=3):
        if not any(active):continue
        diffs={}
        for bits,h in routes.items():
            sign=np.prod([2*z-1 for z,v in zip(bits,active) if v])
            key=tuple(z for z,v in zip(bits,active) if not v)
            diffs[key]=diffs.get(key,0)+sign*h
        count=len(diffs)
        z=paired(sum(diffs.values()),b['group'])
        a=dict(dataset=ds,factor='*'.join(k for k,v in zip(names,active) if v),
               pp=z['macro']/count,lo=z['macro95'][0]/count,hi=z['macro95'][1]/count,
               positive=sum(int(v.sum()>0) for v in diffs.values()),settings=count)
        a.update({f'pp_{r}':v/count for r,v in zip(T,z['pp'])})
        effects.append(a)
        if sum(active)==1:print(ds,a['factor'],*[round(a[k],4) for k in ('pp','lo','hi')],a['positive'])
    return effects

if __name__=='__main__':
    rows,results=[],[]
    for ds in [DEV]+TEST:
        r,e=analyze(ds)
        rows+=r
        results+=e
    output('factorial.csv',rows)
    output('contrasts.csv',results)
