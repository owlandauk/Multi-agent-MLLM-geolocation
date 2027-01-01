from rings25 import *
from sphere import distance3,embed
def options(b,s,k,inputs):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    pts=embed(np.where(ok[:,:,None],b.P,np.nan))
    idx=np.where(k>=14,k-14,k)
    st=pts[i,idx].copy()
    snap=k>=14
    st[snap]=embed(inputs[1][i[snap],idx[snap]])
    # A coarse country point selected by the baseline stays in place.
    raw=b.P[i,idx]
    st[~ok[i,idx]]=embed(raw[~ok[i,idx]])
    d=distance3(st[:,None],pts)
    possible=(d>200)&(d<390)
    direction=pts-(pts*st[:,None]).sum(2,keepdims=True)*st[:,None]
    direction=np.nan_to_num(direction/np.linalg.norm(direction,axis=2,keepdims=True).clip(1e-10))
    candidates=[st[:,None]]
    for margin in [5,25,60]:
        step=np.where(possible,np.minimum(185,d-200+margin),0)
        theta=step[:,:,None]/6371
        candidates.append(st[:,None]*np.cos(theta)+direction*np.sin(theta))
    profile=np.concatenate(candidates,1)
    dist=np.nan_to_num(6371*np.arccos(np.clip(profile@pts.swapaxes(1,2),-1.,1.)),nan=1.e6)
    return profile,dist,d,idx
def select(b,s,idx,dist,d):
    ok=layers(s)[4]
    i=s.i
    step=dist[i[:,None],np.arange(dist.shape[1]),idx[:,None]]
    # New votes just inside the boundary get less credit.
    def score(r,noise):
        return ((.5+.5*np.tanh((r-dist)/noise))*ok[:,None]).sum(2)
    def loss(r):return (((d[:,None]<=r)&(dist>r))&ok[:,None]).any(2)
    safe=~(loss(200)|loss(750)|loss(2500))
    keep=(dist<=200).sum(2)>(d<=200).sum(1,keepdims=True)
    protect=~loss(25)
    out={}
    for name,value in [('200',score(200,20)),('joint',score(200,25)+score(750,80)+score(2500,200)),('local',score(200,50)+.3*score(25,10))]:
        for tag,valid in [('safe',safe),('small',safe&protect),('near',safe&(step<=20)),('best',step<=180)]:
            j=np.where(keep&valid,value-step/1000,-1.e8).argmax(1)
            use=value[i,j]-value[:,0]>.25
            for key,gate in [('direct',idx<6),('weak',(d<=25).sum(1)<=1),('coarse',~s.spec[:,7]),('all',i>=0)]:
                out[name,tag,key]=np.where(use&gate,j,0)
    return out
def case(ds):
    b,s,k,_,_=current24(ds);i=s.i
    pts,dist,d,idx=options(b,s,k,lookup15(ds,b))
    choices=select(b,s,idx,dist,d)
    hit=(distance3(pts,embed(b.gt)[:,None])[:,:,None]<=RADII).astype(int)
    assert np.array_equal(hit[:,0],b.hit[i,k])
    return {key:(hit[i,j]-hit[:,0]).sum(0) for key,j in choices.items()}
if __name__=='__main__':
    data=[case(ds) for ds in DEV]
    y={key:np.stack([d[key] for d in data]) for key in data[0]}
    for k,v in sorted(y.items(),key=lambda z:-z[1][:,2].sum())[:6]: print(k,v[:2].sum(0),v[-1])
    for k,v in sorted(y.items(),key=lambda z:-z[1].sum())[:5]:print(k,v[:2].sum(1),v[-1])
