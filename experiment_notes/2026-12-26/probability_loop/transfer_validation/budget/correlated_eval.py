"""Replay with fixed budgets. Data subsets are applied before allocation."""
from dep_data import ROOT, get, DS, COMB, np, pick, Path, feat, revised
from correlated_routing import first_stage, second_stage, regional, guard

# (first-stage change, second-stage rule, terminal rule)
ARMS = {
    'new':(1,'plan',0),
    'neutral':(0,'neutral',0),
    'same_v':(1,'neutral',0),
    'clean':(1,'clean',0),
    'repeat':(1,'repeat',0),
    'consensus':(0,'consensus',0),
    'agreement':(0,'agreement',0),
    'old_route':(0,'gain_inactive',0),
    'old':(0,'gain_inactive',2),
    'no_guard':(1,'plan',1),
    'old_terminal':(1,'plan',2),
    'no_first':(0,'plan',0),
    'moves':(0,'moves',0),
}
OUT=ROOT/'correlated_v1'

def cohort(name,c):
    if name in DS[:2]:return get(name,c)
    if name=='original':return get(DS[2],c)
    if name=='complete':return get(DS[2],c,'complete')
    b=get(DS[2],c,'remaining')
    if name=='remaining':return b
    assert name=='disjoint'
    with np.load(ROOT/'yfcc26k_authors.npz') as z:
        dev=z['tie']
    with np.load(ROOT/'yfcc26k_cross345.npz') as z:
        old=z['group']
    keep=np.isin(b.tie,dev)&~np.isin(b.group,old)
    assert keep.sum()==1660 and not np.intersect1d(b.group[keep],b.group[~keep]).size
    for key in ('D','hit','a','tie','group','q','eligible','med','ref','city','prior','specific','street'):
        setattr(b,key,getattr(b,key)[keep])
    b.idx=b.idx[:,keep]
    b.vquota,b.xquota=[round(k*keep.sum()/21423) for k in (19281,12796)]
    b.i=np.arange(keep.sum())
    b.tieid=np.argsort(np.argsort(b.tie))
    b.limit=round(b.xquota*.45)
    return b


def outcomes(b):
    h=b.hit
    oldidx=revised(b)
    reg=oldidx.copy()
    guarded=oldidx.copy()
    for j in (0,1):
        for t in (0,1):
            D=b.D.copy()
            if not j:D[:,7,:]=D[:,:,7]=1e6
            if not t:D[:,8,:]=D[:,:,8]=1e6
            m=j*2+t
            spec=bool(j)&b.specific
            reg[m]=regional(D,oldidx[m],b.city,spec)
            guarded[m]=guard(D,reg[m-1],reg[m],b.city,spec) if t else reg[m]
    return np.stack([h[b.i,idx] for idx in (guarded,reg,oldidx)])


def planners(b):
    first=[b.q,first_stage(b.D[:,:7,:7],b.a,b.q)]
    keys=[second_stage(*feat(b,np.full(len(b.i),u,bool))) for u in (0,1)]
    return first,{k:np.column_stack([z[k] for z in keys]) for k in keys[0]}


def schedule(b,q,rank):
    v=pick(b,q,np.ones(len(b.i),bool),b.vquota)
    def select(z,m,n):
        return pick(b,z[b.i,v.astype(int)],m,n)
    el=b.eligible[b.i,v.astype(int)]
    pool=select(b.prior,el,min(int(b.xquota),el.sum()))
    x=select(rank,pool,b.limit)
    assert v.sum()==b.vquota and x.sum()==b.limit
    return 2*v+x
