from hedge25 import *
def actions(b,s,k,inputs):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    pts=embed(np.where(ok[:,:,None],b.P,np.nan))
    idx=np.where(k>=14,k-14,k)
    st=embed(b.P[i,idx])
    snap=k>=14
    st[snap]=embed(inputs[1][i[snap],idx[snap]])
    d=distance3(st[:,None],pts)
    # Determine the direction that increases nearby mass at 200 km.
    direction=pts-(pts*st[:,None]).sum(2,keepdims=True)*st[:,None]
    direction=np.nan_to_num(direction/np.linalg.norm(direction,axis=2,keepdims=True).clip(1e-10))
    candidates=[st[:,None]]
    for width in [15.,50.,100.]:
        strength=np.exp(-.5*((d-200)/width)**2)*(d>25)
        grad=(strength[:,:,None]*direction).sum(1)
        unit=grad/np.linalg.norm(grad,axis=1,keepdims=True).clip(1e-10)
        for move in [10.,20.,24.]:
            angle=move/6371
            aim=st*np.cos(angle)+unit*np.sin(angle)
            candidates.append(np.where((strength.max(1)>.25)[:,None],aim,st)[:,None])
    profile=np.concatenate(candidates,1)
    dist=np.nan_to_num(6371*np.arccos(np.clip(profile@pts.swapaxes(1,2),-1.,1.)),nan=1.e6)
    return profile,dist,d,idx
def select(s,idx,dist,d):
    valid=layers(s)[4]
    def loss(r):return (((d[:,None]<=r)&(dist>r))&valid[:,None]).any(2)
    safe=~(loss(200)|loss(750)|loss(2500))
    keep=(dist<=200).sum(2)>(d<=200).sum(1,keepdims=True)
    protect=~loss(25)
    nearest=(d<=25).sum(1)
    out={}
    for j in range(1,dist.shape[1]):
        for key,ok in [('safe',safe),('better',safe&keep),('small',safe&protect),('both',safe&protect&keep)]:
            use=ok[:,j]
            for label,valid in [('raw',idx<6),('weak',nearest<=1),('g',idx==6),('unresolved',~s.spec[:,7]),('all',s.i>=0)]:
                out[j,key,label]=use&valid
    return out
def study(ds):
    b,s,k,_,_=current24(ds);i=s.i
    pts,dist,d,idx=actions(b,s,k,lookup15(ds,b))
    targets=select(s,idx,dist,d)
    hit=(distance3(pts,embed(b.gt)[:,None])[:,:,None]<=RADII).astype(int)
    assert np.array_equal(hit[:,0],b.hit[i,k])
    return {key:(hit[use,key[0]]-hit[use,0]).sum(0) for key,use in targets.items()}
if __name__=='__main__':
    data=[study(ds) for ds in DEV]
    rows={key:np.stack([r[key] for r in data]) for key in data[0]}
    for k,v in sorted(rows.items(),key=lambda z:-z[1][-1,2])[:5]:print(k,v[:2].sum(0),v[-1])
    for k,v in sorted(rows.items(),key=lambda z:-z[1][-1,2]):
        if v[2,2]>=15 and v[2,1]>=-10 and v[2,0]>=-45: print(k,v[:2].sum(0),v[-1])
