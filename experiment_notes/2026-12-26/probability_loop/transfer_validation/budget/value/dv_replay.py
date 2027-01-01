"""Only the original three development cohorts may be used for policy screening."""
from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import correlated_eval as ref
from correlated_boot import take
from belief import Horizon,observed
from correlated_routing import first_stage,second_stage
from adv_screen import feat
from cross_base import pick
DS=('im2gps3k','yfcc4k','original')
COMB=ref.COMB
CACHE=ref.ROOT/'value_v1'
CACHE.mkdir(exist_ok=True,parents=True)

def setup(name,c):
    b=ref.cohort(name,c)
    b.out=ref.outcomes(b)[0]
    b.vscore=first_stage(b.D[:,:7,:7],b.a,b.q)
    return b

def stage(b,q):
    b.v=pick(b,q,np.ones(len(b.i),bool),int(b.vquota))
    b.allow=b.eligible[b.i,b.v.astype(int)]
    b.pool=pick(b,b.prior,b.allow,min(int(b.xquota),b.allow.sum()))
    b.stop=b.out[2*b.v,b.i]
    b.delta=b.out[2*b.v+1,b.i]-b.stop
    b.f=feat(b,b.v)
    b.orders=second_stage(*b.f)
    return b

def frozen(b):
    return stage(b,b.vscore)

def select(b,key,pool=None):
    if pool is None:pool=b.pool
    return pick(b,key,pool,b.limit)

def evaluate(b,mode,score,method,mask=None):
    # 'router' holds the terminal, shortlist and first stage fixed.
    ev,k,actions,*_=method.decide(b.D[:,7,:7],b.v)
    if mode=='router':
        x=select(b,score,mask)
        return b.stop+x[:,None]*b.delta
    x=select(b,score,np.ones(len(b.i),bool))
    # Mask actual 32B response on rows where no call is paid for.
    obs=observed(np.where(x[:,None],b.D[:,8,:7],1.e6),method.valid)
    a=np.where(x,actions[b.i,obs],k)
    return b.hit[b.i,a]

def probe(b):
    frozen(b)
    out={}
    def add(key,h):out[key]=(h-b.med).sum(0)
    for k in ('plan','neutral','consensus','moves','agreement'):
        x=select(b,b.orders[k])
        add(k,b.stop+x[:,None]*b.delta)
    m=Horizon(b.D[:,:7,:7],b.city)
    gain,k,act,corr,harm=m.decide(b.D[:,7,:7],b.v)
    for tag,q in [('ev',gain),('corr',corr),('blend',b.orders['plan']+gain),('no_feedback',m.plan()[1])]:
        add(tag,evaluate(b,'router',q,m))
    unpaid=m.plan()[1]
    value,_=m.plan(np.partition(unpaid,-b.limit)[-b.limit])
    for key,q in [('pure',value),('myopic',m.plan(1.)[0]),('pre',b.vscore)]:
        stage(b,q)
        gain,*_=m.decide(b.D[:,7,:7],b.v)
        add(key,evaluate(b,'optimal',gain,m))
        add(key+'_routing',evaluate(b,'router',gain,m))
    return out

def compare(func,comb=COMB):
    rows=[[func(setup(ds,c)) for c in comb] for ds in DS]
    return {k:np.array([[v[k] for v in group] for group in rows]) for k in rows[0][0]}

def show(scores,keys,base='neutral'):
    for k in keys:
        d=(scores[k]-scores[base]).mean(1)
        print(k,'total',d.sum(1).round(1),'broad',d[:,4].round(1),'Y4k',d[1].round(1),flush=True)

if __name__=='__main__':
    s=compare(probe,('123','345'))
    show(s,s.keys())
