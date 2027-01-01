"""Sensitivity of acquisition value to the assumed location distribution.
No ground truth used to form either alternative. Extra samples are confined to
reference datasets, and excluded from every target decision.
"""
from replan import *
from tree import R
import gzip

@functools.lru_cache(maxsize=1)
def source_data():
    raw=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    q26=json.load(gzip.open(ref.ROOT/'q3_full.gz'))['rows']
    clean={}
    for s,k in zip(DS,ref.DS[:3]):
        def coordinates(row):
            qs=(q26[row['id']][1:6] if s=='original' else row['Q'][:5])
            pts=[row['B'],*row['C'],*qs,row['G'],row['V'],row['X'],*row['N']]
            return [(t or (None,None))[:2] for t in pts]
        clean[s]={row['tie']:coordinates(row) for row in raw[k]['rows']}
    return clean

def geo(a,b):
    phi,lam=np.moveaxis(np.radians(a),-1,0)
    phi2,lam2=np.moveaxis(np.radians(b),-1,0)
    h=np.sin(.5*(phi-phi2))**2+np.cos(phi)*np.cos(phi2)*np.sin(.5*(lam-lam2))**2
    return 12742*np.arcsin(np.sqrt(np.clip(h,0,1)))

def gains(utilities,symbol):
    dx=utilities[:,1::2]-utilities[:,::2]
    base=utilities[:,2]-utilities[:,0]
    return np.column_stack((base,*[(symbol[:,j,None]==np.arange(4))*dx[:,j,None] for j in [0,1]]))

def history_rewards(name,c):
    b=ref.cohort(name,c)
    pts=points(b)
    ctx,z=inputs(b)
    events=archive_events(b.D,pts,b.specific,b.city)
    raw=source_data()[name]
    full=np.asarray([raw[t] for t in b.tie],float)
    chosen=[5+int(x) for x in c]
    extra=[5+j for j in range(1,6) if 5+j not in chosen]
    support=full[:,[0,1,2,*chosen,*range(11,19)]]
    reserve=full[:,[3,4,5,*extra]]
    actual=support[b.i[:,None],pts.T]
    delta=geo(actual[:,:,None],reserve[:,None])
    check=geo(support[:,3:6],support[:,0:1])
    use=(b.D[:,0,3:6]<1.e5)
    assert np.allclose(check[use],b.D[:,0,3:6][use],atol=.01,rtol=1e-4)
    weak=np.nan_to_num(sum(1/(1+(delta/r)**2) for r in R)).sum(2)/np.maximum(1,np.isfinite(delta).sum(2))
    ok=np.diagonal(b.D,axis1=1,axis2=2)<1e5
    ok[:,6]&=b.city;ok[:,7]&=b.specific
    weights=ok*np.array([1.,.5,.5,1.,1.,1.,1.,1.,1.,.1,.1,.1,.1,.1])
    weights/=np.maximum(1,weights.sum(1,keepdims=True))
    D=b.D[b.i[:,None],pts.T]
    util=sum(1/(1+(D/r)**2+(min(25,r)/r)**2) for r in R)
    sharp=(weights[:,None]*util).sum(2)
    return ctx,z,np.column_stack([gains(u,events[:,39:41]) for u in (weak,sharp)]),b.group

def compare_util(name,c,archive):
    b=read(name,c)
    old=b.stats.copy()
    src=[val for key,val in archive.items() if key!=(name if name in DS[:2] else 'original')]
    h,z,u,g=map(np.concatenate,zip(*src))
    excluded=b.group if name in DS[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,excluded)
    p,stats=calibrate(h[keep],z[keep],u[keep],b.ctx)
    assert np.array_equal(p,b.p)
    with np.load(RESULT/name/(c+'.npz')) as file:base=file['d'][0,5]
    scores=[]
    for alt in (None,0,9):
        if alt is not None:
            b.stats[:,:,[16,27,28,29,30,35,36,37,38]]=stats[:,:,alt:alt+9]
        v=route(b,'bellman','fixed')*100/len(b.i)
        one=route(b,'one','fixed')*100/len(b.i)
        scores.extend([v-base,v-one])
    return np.stack(scores)

if __name__=='__main__':
    data=[]
    for c in COMB:
        archive={ds:history_rewards(ds,c) for ds in DS}
        data.append([compare_util(ds,c,archive) for ds in COHORTS])
    for name,d in zip(COHORTS,np.mean(data,0)):
        print(name,'vs dv / vs one (full, reserved samples, sharp)')
        print(d.mean(1).round(4),'1km',d[::2,0].round(3))
