"""Location-dependent repeatability from unlabeled, photographer-disjoint memory."""
from caps49 import *
from scipy.spatial import cKDTree
from check import combine
from scipy.special import logit
@lru_cache(None)
def locations(ds):
    src='complete' if ds=='disjoint' else ds
    block=source(src)[0];data=[]
    for name in sets[:3]:
        if name==src:continue
        b=source(name)[0]
        keep=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.group[keep],block.group).any() and not np.isin(b.tie[keep],block.tie).any()
        # One effective vote per photographer for each candidate city.
        x=b.P[keep,:7];v=b.P[keep,7];d=b.D[keep,:7,:7]
        names=b.P[keep,9:]
        independent=geo(x,v[:,None])
        evidence=(independent<=200)&b.spec[keep,7,None]
        dense=(d[:,:,:6]<=200).sum(2)
        named=(geo(x[:,:,None],names[:,None])<=200).sum(2)
        high=(dense>=4)&(d[:,:,6]<=200)
        low=(dense<=1)&(d[:,:,6]>200)
        split=np.stack([high,evidence,named>=2,low],2).astype(float)
        # Within-image duplicate replies share evidence.
        w=1/(d<=25).sum(2).clip(1)
        valid=np.isfinite(x[:,:,0])
        data.append((x[valid],w[valid],split[valid],np.broadcast_to(b.group[keep,None],valid.shape)[valid]))
    x,w,y,g=map(np.concatenate,zip(*data))
    _,i,n=np.unique(g,return_inverse=True,return_counts=True)
    w/=np.maximum(n[i.ravel()]/7,1.)**.5
    return cKDTree(unit(x)),w,y,np.average(y,axis=0,weights=w)

def repeatability(ds,q):
    # Partial pooling to global rate for uncommon destinations.
    tree,w,y,prior=locations(ds)
    u=unit(np.nan_to_num(q))
    pts,idx=np.unique(np.round(u.reshape(-1,3),4),axis=0,return_inverse=True)
    result=[]
    for start in range(0,len(pts),2048):
        chunk=pts[start:start+2048]
        link=cKDTree(chunk).sparse_distance_matrix(tree,25/6371,output_type='coo_matrix')
        a=link.row;b=link.col
        count=np.bincount(a,weights=w[b],minlength=len(chunk))
        total=np.stack([np.bincount(a,weights=w[b]*v[b],minlength=len(chunk)) for v in y.T],1)
        rate=(total+8*prior)/(count[:,None]+8)
        result.append(logit(rate)-logit(prior))
    return np.vstack(result)[idx.ravel()].reshape(*q.shape[:-1],-1)

def update(ds,s,x,old):
    # Compare against the actual retained terminal, not the original anchor.
    s.q[:,0]=old;s.d[:,0]=np.nan_to_num(geo(old[:,None],s.x),nan=1.e7)
    s.gap=geo(old[:,None],s.q)
    x=context45(ds,s)
    r=combine(relation(ds,s,x))
    ratio=repeatability(ds,s.q)
    current=ratio[:,:1]
    delta=ratio-current
    mid=r.diff[:,:,2]
    witnesses=x.region.sum(2)
    eligible=s.valid&(s.gap>25)&(mid>0)&(witnesses>=2)&(witnesses>=witnesses[:,:1])
    safe=(r.diff[:,:,3:]>=-.01).all(2)
    gain=r.diff@np.array([.1,.2,.4,.2,.1])
    support=(x.flags.sum(2)>=2)
    bad=(ratio[:,:,1]+ratio[:,:,2])/2
    for name,signal in [('consensus',ratio[:,:,0]),('external',bad),('isolated',-ratio[:,:,3]),
                        ('joint',(ratio[:,:,0]+2*bad-ratio[:,:,3])/4)]:
        better=signal-signal[:,:1]
        for tag,agree in [('wide',True),('pair',support)]:
            # Require a factor-of-two lift over the incumbent and positive geographic utility.
            ok=eligible&safe&agree&(better>np.log(2))&(gain>0.)
            value=np.where(ok,gain+.1*better,0.)
            k=value.argmax(1)
            yield name+'_'+tag,s.q[s.r.i,k]

def inspect(ds):
    b=source(ds)[0];m=solve(ds,plan(ds))
    s,x,old=base(ds,m)
    old=accept(s,old,starting_point(ds))[0]
    pts=dict(update(ds,s,x,old))
    h=hits(ds,old)
    print(ds,flush=True)
    return {k:np.r_[sum(geo(q,old)>0),(hits(ds,q)-h).sum(0)] for k,q in pts.items()}
if __name__=='__main__':
    data=[inspect(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
