"""Isolated decision-value variant. Same callbacks and caps as correlated_v1."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from correlated_inference import (FusionAgent, First, Response, SequentialPlanner, REGIONAL,
    STREETS, CITY_LEVEL, acquire_names, distance, EMPTY, take, d, np, HierarchyAgent7B,
    matrix, first_stage, second_stage, finalize)
from dv_decision import priority

def predict(items,ties,proposal,hierarchy,verifier,v_budget,x_budget,keep=.45):
    n=len(items)
    if not 0<=keep<=1 or not 0<=v_budget<=n or not 0<=x_budget<=n or len(set(ties))!=n or len(ties)!=n:
        raise ValueError('bad budget or tie keys')
    if not n:return []
    def names(j):
        if d(rows[j].a,rows[j].g)<2000:return [EMPTY]*5
        return hierarchy.names(items[j])
    gated=HierarchyAgent7B(lambda j:hierarchy.hierarchy(items[j]),names)
    rows=[FusionAgent(i,proposal,gated) for i in items]
    for j,r in enumerate(rows):r.item=j
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in rows]),
            np.array([distance(r.a,r.g) for r in rows]),
            np.array([r.g[4] in CITY_LEVEL for r in rows]),
            np.array([next((j for j,c in enumerate(r.direct) if c is r.a),0) for r in rows]),
            np.asarray(ties))
    controller=SequentialPlanner(REGIONAL)
    q,state=controller.initial(e,acquire_names(rows,True))
    value=first_stage(matrix([(*r.direct,r.g) for r in rows]),e.medoid,q)
    v=take(value,np.ones(n,bool),e.tie,v_budget)
    paid=[]
    for r,use in zip(rows,v):
        if use:
            r.v=gated.hierarchy(r.item)
            paid.append(r)
        r.decide(use)
    eligible=np.array([r.eligible for r in rows])
    resp=Response(np.array([distance(r.a,r.v) for r in paid]),
                  np.array([distance(r.v,r.g) for r in paid]),
                  np.array([r.v[4] in STREETS for r in paid],bool),
                  np.array([r.v[4] in CITY_LEVEL for r in paid],bool),
                  np.full(len(paid),np.nan),~eligible[v])
    prior=controller.verify_score(e,state,v,resp)
    pool=take(prior,eligible,e.tie,min(x_budget,int(eligible.sum())))
    specific=np.zeros(n,bool)
    street=np.zeros(n,bool)
    specific[v]=resp.street|resp.city
    street[v]=resp.street
    D=matrix([(*r.direct,r.g,r.v) for r in rows])
    score=second_stage(D,e.medoid,e.city,specific,street,prior)['plan']
    score=priority(D,e.medoid,e.city,specific,street,score)
    x=take(score,pool,e.tie,min(round(keep*x_budget),int(pool.sum())))
    for j in np.flatnonzero(x):
        rows[j].x=verifier.verify(items[j])
    return finalize(rows,v,x,e.city,specific)
