from sphere import *
from decision7 import choose

def frontier(s,P,k):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy()
    ok[:,7]&=s.spec[:,7]
    T=embed(np.where(ok[:,:,None],P,np.nan))
    old=T[i,k]
    freq=popularity(s.cc)
    W=ok*(1-freq)
    # Only adjust when no precise geocode is trusted and the chosen
    # location is a weakly supported point.
    d=D[i,k]
    ambiguous=((d[:,:6]<=200).sum(1)<=2)&~s.spec[i,k]&ok[i,k]
    j=np.flatnonzero(ambiguous)
    st=old[j,None];targets=T[j]
    theta=d[j]
    axis=targets-(targets*st).sum(2,keepdims=True)*st
    axis/=np.maximum(1e-10,np.linalg.norm(axis,axis=2,keepdims=True))
    cand=[st]
    for step in (150,350,600):
        phi=step/6371
        cand.append(np.where((theta>step)[:,:,None],st*np.cos(phi)+np.nan_to_num(axis)*np.sin(phi),st))
    new=np.concatenate(cand,axis=1)
    g=6371*np.arccos(np.clip(new@targets.swapaxes(1,2),-1.,1.))
    return j,new,np.nan_to_num(g,nan=1.e6),W[j]

def test(b):
    s=view(b)
    k=choose(s)
    j,new,g,w=frontier(s,b.P,k)
    i,D=s.i,s.D
    old=s.D[i,k];gt=embed(b.gt)
    gtnew=distance3(new,gt[j,None])
    o=b.hit[i,k]
    assert np.array_equal(o[j],(gtnew[:,0,None]<=RADII))
    y={}
    def f(r,noise):
        return (w[:,None]*(1+np.tanh((r-g)/noise))*.5).sum(2)
    U=f(200,150);M=f(750,300);L=f(2500,500)
    for weight in [0,.5,1.]:
        for t in (15,43):
            for cost in [.15,.3,.5]:
                val=(L+M+weight*U)[:,:t].copy()
                val[:,0]+=cost
                idx=val.argmax(1)
                for key,m in [('all',i[j]>=0),('weak',s.ok[j,7]&~s.spec[j,7])]:
                    q=np.where(m,idx,0)
                    hit=gtnew[np.arange(len(j)),q,None]<=RADII
                    y[str((weight,t,cost))+key]=(hit-o[j]).sum(0)
    return y
if __name__=='__main__':
    d=[test(load7(ds)) for ds in DEV]
    disp({k:np.stack([r[k] for r in d]) for k in d[0] if d[-1][k][-1]>=6})
