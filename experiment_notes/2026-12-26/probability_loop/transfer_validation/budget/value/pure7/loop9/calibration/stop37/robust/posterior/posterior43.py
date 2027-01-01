"""Reweight a kernel mixture by background suggestion frequency, not training labels."""
from space43 import *

@lru_cache(None)
def background(ds):
    target='complete' if ds=='disjoint' else ds
    block=source(target)[0]
    cloud=[]
    for k in sets[:3]:
        if k==target:continue
        b=source(k)[0]
        keep=~(np.isin(b.group,block.group)|np.isin(b.tie,block.tie))
        cloud.append(b.P[keep,:7].reshape(-1,2))
    arr=np.vstack(cloud)
    return cKDTree(unit(arr[np.isfinite(arr).all(1)]))

def freq(ds,q):
    tree=background(ds)
    u=unit(np.nan_to_num(q))
    unique,idx=np.unique(np.round(u.reshape(-1,3),5),axis=0,return_inverse=True)
    count=tree.query_ball_point(unique,25/6371,return_length=True)
    return (count[idx.ravel()].reshape(q.shape[:-1])+7)/(tree.n+7)

def cloud43(ds,r):
    # Geocode only nearby city aliases. Do not assign a centroid a city vote.
    dist=geo(r.x,r.lex)
    pts=np.where((dist<=750)[:,:,None],r.lex,r.x)
    pts=np.where((r.s.spec|(np.arange(14)<6))[:,:,None],pts,np.nan)
    pts=np.concatenate([pts,r.city],1)
    pool=np.concatenate([r.p[:,None],pts],1)
    ok=np.isfinite(pts[:,:,0])
    d=np.nan_to_num(geo(pool[:,:,None],pts[:,None]),nan=1.e6)
    per=freq(ds,pts)
    family=np.array([0]*6+[1,2,-1]+[1]*5+[2,2])
    dup=((d[:,1:]<25)&(family[:,None]==family)).sum(2).clip(1)
    support=np.stack([((d<=200)&(family==f)).sum(2) for f in range(3)],2)
    w=ok.astype(float)
    w[:,6]*=2
    w[:,7]*=2
    w[:,14:]*=r.w*(.5+.5*r.match)
    # One unit per prompt family, smear direct predictions slightly and city names less.
    k=.5/(1+(d/200)**4)+.25/(1+(d/750)**4)+.25/(1+(d/2500)**4)
    gap=geo(pool,r.p[:,None])
    return NS(pts=pts,pool=pool,w=w,dup=dup,k=k,per=per,fam=family,d=d,support=support,gap=gap)

def posterior(c,power=.25,discount=.5):
    weights=c.w/c.dup**discount
    weights*=np.minimum(4,(.001/c.per)**power)
    score=0.
    for f,prior in [(0,1.),(1,1.),(2,1.)]:
        w=weights*(c.fam==f)
        w/=w.sum(1,keepdims=True).clip(1)
        score=score+prior*(c.k*w[:,None]).sum(2)
    return score

def changes(r,c,score):
    support=(c.support>0).sum(2)
    active=(c.gap>200)&(c.gap<20000)&(support>=2)
    j=np.where(active,score,-1e9).argmax(1)
    gain=score[r.i,j]-score[:,0]
    gap=c.gap[r.i,j]
    for tag,gate in [('all',r.i>=0),('near',gap<=2500),('local',gap<=750),('stronger',support[r.i,j]>support[:,0]),('single',support[:,0]<2),('weak',c.support[:,0,0]<2)]:
        yield tag,c.pool[r.i,j],np.where(gate&active[r.i,j],gain,-1)

def scan(ds):
    r=original(ds);c=cloud43(ds,r)
    base=hits(ds,r.p)
    rows={}
    for power in [0,.25,.5]:
        for discount in [0.,.5,1.]:
            score=posterior(c,power,discount)
            for tag,q,gain in changes(r,c,score):
                delta=hits(ds,q)-base
                for threshold in [0.,.25,.5]:
                    mask=gain>threshold
                    rows[power,discount,tag,threshold]=np.r_[mask.sum(),delta[mask].sum(0)]
    return rows

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for col in [3,slice(1,None)]:
        for k,z in sorted(allz.items(),key=lambda x:x[1][:3,col].sum(),reverse=True)[:5]:
            print(k,'m',z[:,0],'net',z[:,1:].sum(1),'200',z[:,3],'dis',z[3,1:])
    print('positive disjoint 200',max(z[3,3] for z in allz.values()))
