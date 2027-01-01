from experiment import *
from evidence7 import popularity
from itertools import product

def grid_freq(b,r):
    q=np.floor((np.nan_to_num(b.P,nan=-777.)+[90,180])*111/r).astype(np.int32)
    key=q[:,:,0]*100000+q[:,:,1]
    _,j=np.unique(key,return_inverse=True)
    j=j.reshape(key.shape)
    h=np.bincount(j[:,:7].ravel(),minlength=int(j.max())+1).astype(float)
    return h[j]/h.sum()

def gains2(b):
    s=view(b)
    i,D,a,k=s.i,s.D,s.a,s.k
    prob=popularity(s.cc)
    z=layers(s)
    m,h,ex,country,fine,w,src,reg=z
    p,q,e=estimates(s,z,1,1)
    out={}
    base=terminal(s,'oploc')
    out['base']=base
    for radius in [25,200,750]:
        fr=grid_freq(b,radius)
        for t in (1,2,-1):
            wr=w*np.exp(-t*np.sqrt(fr))
            mm=(src*wr[:,None]).sum(2)
            hh=(reg*wr[:,None]).sum(2)
            far=mm+2*hh+4*country
            mid=mm+hh+2*p+q
            cand=resolve(s,z,mid,far,local=True)
            out[str(radius)+'/'+str(t)]=cand
    for j in (0,6,7,9):
        for weight in (.5,1.5,2.):
            wr=w.copy()
            if j==9:wr[:,9:]*=weight
            else:wr[:,j]*=weight
            mm=(src*wr[:,None]).sum(2)
            hh=(reg*wr[:,None]).sum(2)
            far=mm+2*hh+4*country
            mid=mm+hh+2*p+q
            out['src'+str(j)+'/'+str(weight)]=resolve(s,z,mid,far,local=True)
    return {k:(b.hit[i,val]-b.hit[i,base]).sum(0) for k,val in out.items()}
if __name__=='__main__':
    r=[gains2(load7(ds)) for ds in DEV]
    disp({k:np.stack([v[k] for v in r]) for k in r[0]})
