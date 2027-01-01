"""Prediction-only code. A is the medoid of six direct 7B predictions.
The V stage sees only direct predictions and G. X is never observed by routing.
"""
from dataclasses import dataclass
import numpy as np

R=np.array([200.,750.,2500.])
LV=np.array([[.70,.22,.08],[.32,.42,.26],[.12,.38,.50],[.04,.21,.75]])
LX=np.array([[.70,.20,.10],[.30,.50,.20],[.15,.50,.35],[.08,.22,.70]])

@dataclass(frozen=True)
class First:
    d:np.ndarray
    g:np.ndarray
    city:np.ndarray
    medoid:np.ndarray
    tie:np.ndarray

@dataclass(frozen=True)
class Response:
    distance:np.ndarray
    agreement:np.ndarray
    street:np.ndarray
    city:np.ndarray
    confidence:np.ndarray
    closed:np.ndarray

def first_record(b):
    return First(b['dist'],b['geo'],b['city'],b['anchor_col'],b['tie'])

def paid_response(b,mask):
    return Response(b['av'][mask],b['vg'][mask],b['v_street'][mask],b['v_city'][mask],
                    b['v_score'][mask],~b['eligible'][mask,1])

def kernel(d):
    return 1/(1+(d[...,None]/R)**2)

def prior(e,model='neutral',ablation='full'):
    ok=e.d<1e5
    if model.startswith('loo'):
        ok=ok.copy()
        ok[np.arange(len(ok)),e.medoid]=False
    base=np.array([.25,.5,.75]) if 'uniform' in model else np.full(3,.5)
    y=(kernel(e.d)*ok[...,None]).sum(1)
    n=ok.sum(1,keepdims=True)
    ng=(e.city&(e.g<1e5))[:,None].astype(float)
    g=kernel(e.g)*ng
    strength=0. if ablation=='no_sl' else 2.
    def opinion(y,n):
        scale=np.where(n>0,n+strength,1.)
        a=y/scale
        b=(n-y)/scale
        return a,b,1-a-b
    a,b,u=opinion(y,n)
    c,d,v=opinion(g,ng)
    conflict=a*d+b*c
    belief=a*c+a*v+u*c
    unknown=u*v+conflict
    cdf=belief+unknown*base
    if ablation=='mean':cdf=.5*(a+u*base+c+v*base)
    if ablation=='raw':cdf=np.where(n+ng>0,(y+g)/np.maximum(n+ng,1),base)
    if ablation=='dempster':cdf=(belief+u*v*base)/(1-conflict)
    cdf=np.maximum.accumulate(np.clip(cdf,0.,1.),axis=1)
    p=np.diff(np.column_stack([np.zeros(len(y)),cdf,np.ones(len(y))]),axis=1)
    return p,conflict,unknown

def histogram(d,ok,edges):
    cls=np.searchsorted(edges,d)
    return np.stack([((cls==j)&ok).sum(1) for j in range(3)],axis=1)

def channels(e,channel,mix,tab=None):
    if tab is not None:return tab
    n=len(e.g)
    if channel in ('old','geometry'):
        return np.broadcast_to(LV,(n,4,3)),np.broadcast_to(LX,(n,4,3))
    ok=e.d<1e5
    ok[np.arange(n),e.medoid]=False
    pv=histogram(e.d,ok,[200.,750.]).astype(float)
    px=histogram(e.d,ok,[200.,2500.]).astype(float)
    if channel in ('echo','geocode'):
        g=np.eye(3)[np.searchsorted([200.,750.],e.g)]*e.city[:,None]
        pv=pv+3*g if channel=='echo' else 4*g
    def blend(mat,hist):
        # A draw can echo pre-existing evidence independently of the true ring.
        q=(hist+.5)/(hist.sum(1,keepdims=True)+1.5)
        return (1-mix)*mat[None,:,:]+mix*q[:,None,:]
    return blend(LV,pv),blend(LX,px)

def cond(p,L):
    joint=p[...,None]*L
    prob=joint.sum(-2)
    post=np.swapaxes(joint,-2,-1)/prob[...,None]
    return prob,post

def risk(p):
    z=p.cumsum(-1)[...,:3]
    return (z*(1-z)).mean(-1)

def x_value(p,L):
    prob,post=cond(p,L)
    return risk(p)-(prob*risk(post)).sum(-1)+.2*(p[...,2]*L[...,2,1]+p[...,3]*L[...,3,2])

def prepare_stage(e,model='neutral',channel='geometry',mix=0.,ablation='full',tab=None):
    p,k,u=prior(e,model,ablation)
    lv,lx=channels(e,channel,mix,tab)
    pv,post=cond(p,lv)
    px,_=cond(p,lx)
    gain=risk(p)-(pv*risk(post)).sum(1)+.2*p[:,0]*lv[:,0,0]
    future=np.maximum(0,x_value(post,lx[:,None,:,:])-.003)
    future[:,0]=0
    q=gain+(pv*future).sum(1)-np.maximum(0,x_value(p,lx)-.003)
    if ablation=='myopic':q=gain
    return dict(p=p,k=k,u=u,lv=lv,lx=lx,pv=pv,px=px,post=post,q=q)

def take(priority,allowed,tie,n):
    ids=np.flatnonzero(allowed)
    if len(ids)<n:raise ValueError('Requested more calls than the number of eligible rows')
    order=np.lexsort((tie[ids],-priority[ids]))
    out=np.zeros(len(tie),bool)
    out[ids[order[:n]]]=True
    return out

def v_priority(e,state,kind='none',weight=0.):
    q=state['q']
    k=state['k'].mean(1)
    if kind=='seek':q=q+weight*k
    if kind=='avoid':q=q-weight*k
    if kind=='ignorance':q=q+weight*state['u'].mean(1)
    return q

def update_stage(e,state,mv,resp,channel,feedback='full'):
    p=state['p'].copy()
    ids=np.flatnonzero(mv)
    assert len(resp.distance)==len(ids)
    obs=np.searchsorted([200.,750.],resp.distance)
    if channel=='old':
        obs=np.where(resp.closed,0,np.where((resp.distance>750)&(resp.distance<1e5),2,1))
    after=state['post'][ids,obs]
    rel=(resp.distance<1.e5).astype(float) if channel!='old' else np.ones(len(ids))
    if feedback=='discount':
        rel*=np.where(resp.street,1.,np.where(resp.city,.75,.25))
    if feedback=='dependent':
        rel*=np.where((resp.agreement<25)&e.city[ids],.25,1.)
    if feedback=='confidence':rel*=np.nan_to_num(resp.confidence,nan=.5)
    if feedback=='off':rel*=0
    p[ids]=rel[:,None]*after+(1-rel[:,None])*p[ids]
    return p

def x_priority(e,state,post,mv,resp,kind='none',weight=0.,protect=True):
    score=x_value(post,state['lx'])
    k=state['k'].mean(1)
    if kind=='seek':score+=weight*k
    if kind=='avoid':score-=weight*k
    if kind in ('residual','confirm','opposition'):
        # Resolve conflict by another source if V disagrees with both the anchor and G.
        ids=np.flatnonzero(mv)
        far=resp.distance>750
        valid=resp.distance<1.e5
        agrees=(resp.agreement<=200)&e.city[ids]
        scale=np.ones(len(mv))
        if kind=='residual':scale[ids]=np.where(agrees,.25,np.where(far&valid,2.,1.))
        if kind=='confirm':scale[ids]=np.where(agrees,2.,.25)
        if kind=='opposition':
            z=kernel(resp.distance)
            f=state['p'][ids].cumsum(1)[:,:3]
            k=k.copy()
            k[ids]=np.where(valid,(z*(1-f)+(1-z)*f).mean(1),k[ids])
        score+=weight*k*scale
    if protect:score=score+(np.ptp(score)+1)*e.city
    return score

