"""Three Qwen2.5 direct coordinates followed by three Qwen3 draws.
Supply the 7B greedy response and a samples callback returning two 7B
and three 8B records. Geocoding, names and hierarchy remain on 7B.
"""
from cross_final import information
from obs_inference import (FusionAgent,First,Response,SequentialPlanner,REGIONAL,
    STREETS,CITY_LEVEL,acquire_names,distance,resolve,EMPTY,take,d,xy,priority,np)
from workflow import HierarchyAgent7B

def final_point(row,with_v,with_x):
    def record(p):
        return (*p,None,None,None) if p else EMPTY
    def support(p,src):
        return sum(d(p,z)<=2500 for z in src)
    stop=record(resolve(row,with_v,False))
    result=record(resolve(row,with_v,True)) if with_x else stop
    q=row.direct[3:]
    if d(stop,result)>2500 and support(stop,q)>support(result,q):
        result=stop
    a=row.a
    if (d(a,result)>1500 and support(a,q)>=2 and support(a,row.direct[:3])>=2
            and support(a,q)>support(result,q)):
        result=a
    return xy(result)

def predict(items,ties,proposal,hierarchy,verifier,v_budget,x_budget,keep=.45,mode="pivot"):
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
    elif mode in ("pivot","neutral","cross","blind","flat"):
        gdist=np.array([[distance(r.g,c) for c in r.direct] for r in rows])
        score=information(e.d,e.g,e.city,gdist,prior,mode)
    else: raise ValueError(mode)
    x=take(score,pool,e.tie,min(round(keep*x_budget),int(pool.sum())))
    for j in np.flatnonzero(x):
        rows[j].x=verifier.verify(items[j])
    return [final_point(r,v[j],x[j]) for j,r in enumerate(rows)],pool
