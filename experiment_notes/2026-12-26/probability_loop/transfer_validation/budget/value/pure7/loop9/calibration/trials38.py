from trials37 import *
from locked37 import *
from copy import deepcopy
def cases38(small=True):
    for j,(b,s,k,w,h,inputs) in enumerate(cases37(small)):
        lookup=access37(DEV[min(j,2)],b,s)
        g=lookup.places
        g[:,7:]=np.nan
        actual=refine(b,s,k,inputs)
        old=correct37(b,s,actual,inputs,g)
        points=points37(b,inputs,g)
        pos=np.where(s.ok[:,:,None],b.P,np.nan)
        y=geo(points,b.gt[:,None])[:,:,None]<=RADII
        if j<2:
            with np.load(F37/DEV[j]/'arms.npz') as z:
                assert str(z['model'])==ver37()
                assert np.array_equal(old,simulate(b,z['t111'],z['q111'],z['n111']))
        yield b,s,k,w,inputs,g,old,y.astype(np.int8),lookup
def assess38(fn,small=True):
    data=[]
    for b,s,k,w,inputs,g,old,h,lookup in cases38(small):
        choices=fn(b,s,k,w,inputs,g,old,lookup)
        base=h[s.i,old]
        data.append({key:(h[s.i,v]-base).sum(0) for key,v in choices.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def replace38(b,s,g,which):
    # Recalculate distances for candidates with an alternative static geocode.
    p=np.where(s.ok[:,:,None],b.P,np.nan)
    p[which]=g[which]
    x=deepcopy(s)
    d=np.nan_to_num(geo(p[:,:,None],p[:,None]),nan=1.e6)
    mask=which[:,:,None]|which[:,None]
    x.D[mask]=d[mask]
    return x
def rerank38(b,s,k,w,inputs,g,old,lookup):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    diff=geo(g,np.where(s.ok[:,:,None],b.P,np.nan))
    out={}
    for tag,use in [('mid',(diff>25)&(diff<=750)),('wide',(diff>25)&(diff<=2500)),('very',diff>750),('near',(diff>200)&(diff<=750))]:
        use[:,6:]=False
        x=replace38(b,s,g,use)
        finish,m,f,mat,z,oldx=terms(x)
        _,_,_,_,_,olds=terms(s)
        support=(x.D[:,:,:6]<=200).sum(2)
        for key,j in [('fuse',oldx),('med',np.where(valid,m+f,-1e9).argmax(1)),('local',np.where(valid,support+.05*m,-1e9).argmax(1))]:
            alt=np.where(use[i,j],20+j,j)
            gap=x.D[i,k,j]
            ok=(j!=k)&(gap>200)&(oldx!=olds)
            for label,gate in [('all',i>=0),('near',gap<=2500),('far',gap>2500),('direct',k<6),('g',k==6),('v',~s.spec[:,7])]:
                out[tag,key,label]=np.where(ok&gate,alt,old)
    return out
if __name__=='__main__':rank37(assess38(rerank38))
