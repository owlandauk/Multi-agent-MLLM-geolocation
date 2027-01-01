"""Three Qwen2.5 direct coordinates followed by three Qwen3 draws.
Supply the 7B greedy response and a samples callback returning two 7B
and three 8B records. Geocoding, names and hierarchy remain on 7B.
"""
from cross_final import information
from obs_inference import (FusionAgent,First,Response,SequentialPlanner,REGIONAL,
    STREETS,CITY_LEVEL,acquire_names,distance,resolve,EMPTY,take,d,xy,priority,np)
from workflow import HierarchyAgent7B

from cross_inference import final_point
from rel_model import channels as routes
from reliability import accept32

def verified_point(row,v,x):
    if not x:return final_point(row,v,False)
    stop=final_point(row,v,False)
    result=final_point(row,v,True)
    points=(*row.direct,row.g,row.v,row.x)
    def distances(p):
        return np.array([[distance(p,z) for z in points]])
    sr=(*stop,None,None,None) if stop else EMPTY
    kr=(*result,None,None,None) if result else EMPTY
    specific=np.array([v and row.v[4] in (CITY_LEVEL|STREETS)])
    code=accept32(distances(sr),distances(kr),distances(row.x),
                  np.array([distance(sr,kr)]),specific,'joint')[0]
    if code>0:return xy(row.x)
    if code<0:return stop
    return result


def features(rows,e,v,resp,prior):
    # Numerical agreement with the frozen spherical-distance implementation.
    P=np.asarray([[xy(p) or (np.nan,np.nan) for p in (*r.direct,r.g,r.v)] for r in rows])
    la,lo=np.moveaxis(np.radians(P[:,:,None,:]),-1,0)
    lat,lon=la.swapaxes(1,2),lo.swapaxes(1,2)
    h=np.sin((lat-la)/2)**2+np.cos(lat)*np.cos(la)*np.sin((lo-lon)/2)**2
    D=np.nan_to_num(12742*np.arcsin(np.sqrt(np.clip(h,0,1))),nan=1.e6)
    specific=np.zeros(len(v),bool)
    street=np.zeros(len(v),bool)
    specific[v]=resp.street|resp.city
    street[v]=resp.street
    return routes(D,e.medoid,e.city,specific,street,prior)

def predict(items,ties,proposal,hierarchy,verifier,v_budget,x_budget,keep=.45,mode="gain_inactive"):
    n=len(items)
    if not 0<=keep<=1 or not 0<=v_budget<=n or not 0<=x_budget<=n or len(set(ties))!=n or len(ties)!=n:
        raise ValueError('bad budget or tie keys')
    def names(j):
        if d(rows[j].a,rows[j].g)<2000:return [EMPTY]*5
        return hierarchy.names(items[j])
    def hierarchy_at(j):
        return hierarchy.hierarchy(items[j])
    gated=HierarchyAgent7B(hierarchy_at,names)
    rows=[FusionAgent(i,proposal,gated) for i in items]
    for j,r in enumerate(rows):r.item=j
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
            r.v=gated.hierarchy(r.item)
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
    else:
        score=features(rows,e,v,resp,prior)[mode]
    x=take(score,pool,e.tie,min(round(keep*x_budget),int(pool.sum())))
    for j in np.flatnonzero(x):
        rows[j].x=verifier.verify(items[j])
    return [verified_point(r,v[j],x[j]) for j,r in enumerate(rows)],pool
