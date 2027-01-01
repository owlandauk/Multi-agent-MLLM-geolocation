"""One output per item, acquired from callbacks. Skipped observations are unavailable."""
import sys
from pathlib import Path
import numpy as np
from stopping import priority
from obs_channel import sensor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from selected import selected_record
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'correction_gain'))
from workflow import FusionAgent, First, Response, take, distance, acquire_names
from dispatch import CITY_LEVEL,STREETS,EMPTY,d,xy
from sequential_gain import SequentialPlanner, REGIONAL

def resolve(r,v_on,x_on):
    a,g,v,x=r.a,r.g,r.v,r.x
    k=selected_record(r.direct,g,r.names or (),v if v_on else None,x if x_on else None)
    ag=d(a,g)
    na=sum(d(a,p)<=200 for p in r.direct)
    city=g[4] in CITY_LEVEL
    if not xy(k) or not xy(a):return xy(k)
    if x_on and city and ag>200 and d(a,x)>200 and k is not v and xy(x):
        if d(k,x)>200 and sum(d(x,p)<=200 for p in r.direct)>=na:
            k=x
    if k is g and 200<ag<=500 and na>=3:k=a
    if v_on and k is v and city and ag<=25 and d(a,v)>25 and min(d(v,t) for t in r.direct)>100:
        k=g
    return xy(k)

def predict(items,ties,proposal,hierarchy,verifier,v_budget,x_budget,keep=.45,mode="sensor"):
    n=len(items)
    if not 0<=keep<=1 or not 0<=v_budget<=n or not 0<=x_budget<=n or len(set(ties))!=n or len(ties)!=n:
        raise ValueError('bad budget or tie keys')
    rows=[FusionAgent(i,proposal,hierarchy) for i in items]
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in rows]),
            np.array([distance(r.a,r.g) for r in rows]),
            np.array([r.g[4] in CITY_LEVEL for r in rows]),
            np.array([next((j for j,c in enumerate(r.direct) if c is r.a),0) for r in rows]),
            np.asarray(ties))
    controller=SequentialPlanner(REGIONAL)
    nm=acquire_names(rows,True)
    q,state=controller.initial(e,nm)
    v=take(q,np.ones(n,bool),e.tie,v_budget)
    paid=[]
    for r,use in zip(rows,v):
        if use:
            r.v=hierarchy.hierarchy(r.item)
            paid.append(r)
        r.decide(use) # mark eligibility, no verifier callback
    eligible=np.array([r.eligible for r in rows])
    resp=Response(np.array([distance(r.a,r.v) for r in paid]),
                  np.array([distance(r.v,r.g) for r in paid]),
                  np.array([r.v[4] in STREETS for r in paid],bool),
                  np.array([r.v[4] in CITY_LEVEL for r in paid],bool),
                  np.full(len(paid),np.nan),~eligible[v])
    prior=controller.verify_score(e,state,v,resp)
    pool=take(prior,eligible,e.tie,min(x_budget,int(eligible.sum())))
    if mode=='rule':
        score=priority(e.d,e.g,e.city,prior,'rule')
    elif mode in ('sensor','flat','mass'):
        av=np.full(n,1e6)
        vg=av.copy()
        specific=np.zeros(n,bool)
        av[v],vg[v],specific[v]=resp.distance,resp.agreement,resp.street|resp.city
        score=sensor(e.d,e.g,e.city,prior,av,vg,specific,None,None,
                     scheme='mass' if mode=='mass' else 'isolated',baseline=(mode=='flat'))
    else: raise ValueError(mode)
    x=take(score,pool,e.tie,min(round(keep*x_budget),int(pool.sum())))
    for j in np.flatnonzero(x):
        r=rows[j]
        r.x=verifier.verify(r.item)
    return [resolve(r,v[j],x[j]) for j,r in enumerate(rows)],pool
