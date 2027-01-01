"""Paired replay for a change in proposal backbone only. No fitted models."""
from obs_transfer import *
from obs_channel import sensor
from stopping import priority
from obs_inference import FusionAgent,First,Response,SequentialPlanner,REGIONAL,STREETS,CITY_LEVEL,acquire_names,distance,resolve,EMPTY
from dispatch import center,d
from obs_validate import compare
def make(ds,reader,restricted=False):
    b=read(ds)
    q=np.load(DIR/(ds+'_q3.npz'))
    mask=q.get('mask',np.ones(len(b.x),bool))
    rows=[r for r,use in zip(reader.data[ds]['rows'],mask) if use]
    if ds==DS[2]:
        pts=json.load(gzip.open(DIR/'q3_y26.gz'))['rows']
        draws=[[p+[None,None,None] for p in pts[r['id']]] for r in rows]
    else:draws=[[r['Q'][5],*r['Q'][:5]] for r in rows]
    n=len(rows)
    vb,xb=[round(m.sum()*mask.mean()) for m in (b.v,b.x)]
    assert np.array_equal(b.tie[mask],[r['tie'] for r in rows])
    proposals=[[r['B'],*r['C'][:2],*z[3:]] for r,z in zip(rows,draws)]
    prop=ProposalAgent7B(lambda j:proposals[j][0],lambda j:proposals[j][1:],lambda j:rows[j]['G'])
    paid=np.zeros(n,bool)
    def names(j):
        if restricted and d(R[j].a,R[j].g)<2000:return [EMPTY]*5
        paid[j]=True
        return rows[j]['N']
    hier=HierarchyAgent7B(lambda j:rows[j]['V'],names)
    R=[FusionAgent(i,prop,hier) for i in range(n)]
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in R]),
            np.array([distance(r.a,r.g) for r in R]),
            np.array([r.g[4] in CITY_LEVEL for r in R]),
            np.array([next((j for j,c in enumerate(r.direct) if c is r.a),0) for r in R]),b.tie[mask])
    controller=SequentialPlanner(REGIONAL)
    nm=acquire_names(R,True)
    prior,state=controller.initial(e,nm)
    elig=[];scores=[];h=[]
    for j in [False,True]:
        for r in R:
            r.eligible=False
            r.x=EMPTY
            r.v=hier.hierarchy(r.item) if j else EMPTY
            r.decide(j)
        eligible=np.array([r.eligible for r in R])
        elig.append(eligible)
        resp=Response(np.array([distance(r.a,r.v) for r in R]),np.array([distance(r.v,r.g) for r in R]),
              np.array([r.v[4] in STREETS for r in R],bool),np.array([r.v[4] in CITY_LEVEL for r in R],bool),np.full(n,np.nan),~eligible)
        use=np.full(n,j)
        active=Response(resp.distance[use],resp.agreement[use],resp.street[use],resp.city[use],np.full(use.sum(),np.nan),~eligible[use])
        pre=controller.verify_score(e,state,use,active)
        feat=(e.d,e.g,e.city,pre,resp.distance,resp.agreement,resp.street|resp.city,None,None)
        scores.append(dict(prior=pre,rule=priority(e.d,e.g,e.city,pre,'rule'),
            sensor=sensor(*feat,scheme='isolated'),flat=sensor(*feat,scheme='isolated',baseline=True),mass=sensor(*feat)))
        for k in [False,True]:
            out=[]
            for row,r in zip(rows,R):
                r.x=row['X'] if k else EMPTY
                p=resolve(r,j,k)
                out.append((haversine(*p,*row['gt']) if p else np.inf)<=T)
            h.append(out)
    cache=dict(tie=e.tie,group=b.group[mask],q=prior,eligible=np.column_stack(elig),h=np.array(h,np.int8),vquota=vb,xquota=xb,
        ref=b.ref[mask],labels=b.labels[mask][:,:4],direct=q['direct'][mask],med=q['med'][mask],name_count=paid.sum())
    print(ds,'names',paid.sum(), 'orig',b.nm[mask].sum(),flush=True)
    for key in scores[0]:cache[key]=np.column_stack([s[key] for s in scores])
    np.savez(DIR/(ds+('_restricted' if restricted else '_half')+'.npz'),**cache)
if __name__=='__main__':
    reader=Reader()
    for restricted in (False,True):
        for ds in [DS[1],DS[0],DS[2]]:make(ds,reader,restricted)
