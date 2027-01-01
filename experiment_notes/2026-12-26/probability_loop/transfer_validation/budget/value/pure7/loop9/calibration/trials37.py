"""Development only. Replay V35 decisions and score revised terminals."""
from locked35 import *
from potential32 import compact32
from batches26 import batches
def cases37(small=True):
    batch=batches()
    for j,(b,x,t,p,q,now,n,simple,h) in enumerate(compact32()):
        if j>=3 and not small:break
        q=q+.2*(x[:,7]-x[:,4])*(1-selector(b,p)['agree'])
        m=routes(b,q,n)
        actual=t[m,b.i]
        if j<3:
            ds=DEV[j]
            names=geoinfo(ds).named
            inputs=lookup15(ds,b)
            if j<2:
                with np.load(F35/ds/'arms.npz') as z:
                    assert str(z['model'])==ver35()
                    assert np.array_equal(actual,simulate(b,z['t111'],z['q111'],z['n111']))
        else:
            bb,idx,inputs,*_=next(batch)
            assert np.array_equal(bb.tie,b.tie)
            names=geoinfo('original').named[idx]
        s=visible(b,m>=2,m%2==1)
        k=np.where(actual>=14,actual-14,actual)
        ix=np.tile(np.arange(14),(len(b.i),1))
        for col in range(6):ix[:,col]=refine(b,s,b.i*0+col,inputs)
        assert np.array_equal(ix[b.i,k],actual)
        yield b,s,k,np.where(s.ok,names,''),h[b.i[:,None],ix],inputs
def assess37(fn,small=True):
    data=[]
    for b,s,k,names,h,inputs in cases37(small):
        choices=fn(b,s,k,names)
        baseline=h[s.i,k]
        data.append({key:(h[s.i,v]-baseline).sum(0) for key,v in choices.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def rank37(y):
    def measure(x):
        small=x[3:]; totals=x[:3].sum(1)
        return (int(totals.min()>=0),int(min(x[:3,4].min(),x[:3,:2].sum(1).min())>=-1),int(min(x[2,2],small[:,2].sum())),int(small.sum()))
    def show(k,v):
        print(k,v[:2].sum(1),v[2],v[3:].sum(0),int((v[3:,2]>0).sum()),int((v[3:,2]<0).sum()))
    for k,v in sorted(y.items(),key=lambda z:measure(z[1]),reverse=True)[:5]:show(k,v)
    for k,v in sorted(y.items(),key=lambda z:-z[1][2,2])[:3]:show(k,v)
if __name__=='__main__':
    for j,(b,s,k,w,h,_) in enumerate(cases37()):
        if j>2:break
        for tag,mask in [('direct',k<6),('g',k==6),('v',k==7),('n',k>=9)]:
            p=h[s.i,k,2];d=h[:,:6,2]
            potential=((1-p)*d.max(1)*mask).sum()
            print(j,tag,mask.sum(),p[mask].sum(),potential,
                  ((d-p[:,None])*mask[:,None]).sum(0),((h[s.i,s.a,2]-p)*mask).sum())
