from cover13 import *
from sphere import embed,distance3

def candidates(b,s,k):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    near=D[i,k]
    uncertain=~s.spec[i,k]&ok[i,k]&(((near<25)&ok).sum(1)==1)
    j=np.flatnonzero(uncertain)
    T=embed(np.where(ok[j,:,None],b.P[j],np.nan))
    st=T[np.arange(len(j)),k[j]][:,None]
    az=T-(T*st).sum(2,keepdims=True)*st
    az=np.nan_to_num(az/np.linalg.norm(az,axis=2,keepdims=True).clip(1.e-10))
    pts=[st]
    for step in (15,60,130):
        delta=step/6371
        Y=np.where((near[j,:,None]>step)&ok[j,:,None],st*np.cos(delta)+az*np.sin(delta),st)
        pts.append(Y)
    pts=np.concatenate(pts,1)
    gap=np.nan_to_num(6371*np.arccos(np.clip(pts@T.swapaxes(1,2),-1.,1.)),nan=1.e6)
    weight=(1-popularity(s.cc))*ok
    return j,pts,gap,weight[j]

def test(ds):
    b,s,k,t=current(ds)
    j,pts,g,w=candidates(b,s,k)
    gt=embed(b.gt)
    new=distance3(pts,gt[j,None])[:,:,None]<=RADII
    old=b.hit[j,k[j]]
    assert np.array_equal(old,new[:,0])
    out={}
    for tag,scales in [('all',[200,750,2500]),('far',[2500]),('near',[200]),('both',[750,2500])]:
        for smooth in [.05,.25]:
            f=sum((1.+np.tanh((1-g/r)/smooth))*.5 for r in scales)
            potential=(f*w[:,None]).sum(2)
            safe=(((g[:,0:1]<=2500)&(g>2500))|((g[:,0:1]<=750)&(g>750))|((g[:,0:1]<=200)&(g>200))).any(2)
            for label,valid in [('safe',~safe),('all',g[:,:,0]>=0)]:
                adjusted=np.where(valid,potential,-1e8)
                for cost in [.1,.5,1.]:
                    score=adjusted.copy();score[:,0]+=cost
                    select=score.argmax(1)
                    out[(tag,smooth,label,cost)]=(new[np.arange(len(j)),select]-old).sum(0)
    return out
if __name__=='__main__':
    data=[test(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if v.sum()>=5 and v.sum(1).min()>=-2:print(k,v.ravel())
