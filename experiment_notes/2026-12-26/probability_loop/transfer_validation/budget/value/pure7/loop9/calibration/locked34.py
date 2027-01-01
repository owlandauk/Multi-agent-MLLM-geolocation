"""Refine a regional prediction when both distinct places and prompt families support it."""
from locked32 import *
F34=DATA/'locked34'
def ver34():
    return hashlib.sha256(ver32().encode()+Path(__file__).read_bytes()).hexdigest()
def region34(s,k,names):
    i,D=s.i,s.D
    valid=layers(s)[4]
    w=np.where(valid,names,'')
    same=(w[:,:,None]==w[:,None])&(s.cc[:,:,None]==s.cc[:,None])
    mass=(w!='')/same.sum(2).clip(1)
    def gain(x):return x-x[i,k,None]
    def count(r):return ((D<=r)@mass[:,:,None])[:,:,0]
    near=count(25); city=count(200)
    stable=(gain(count(750))>=-1.e-6)&(gain(count(2500))>=-1.e-6)
    d=(D[:,:,:6]<=200).sum(2)
    v=(D[:,:,7]<=200)&valid[:,7,None]
    g=(D[:,:,6]<=200)&valid[:,6,None]
    n=((D[:,:,9:]<=200)&valid[:,None,9:]).sum(2)
    families=(d>=1)*1.+g+v+(n>0)
    gap=D[i,k]
    country=(s.cc==s.cc[i,k,None])&(s.cc!=0)
    # Within a city radius, require a new contributing prompt family and a distinct place.
    close=valid&stable&(gap>25)&(gap<=200)&g&(gain(families)>0)&(gain(city)>1e-6)&(k[:,None]<6)
    # For larger moves, require two N confirmations and a higher combined vote.
    regional=valid&stable&country&(gap>200)&(gap<=2500)&(n>=2)&(gain(d+city)>1e-6)
    def best(ok,score):return np.where(ok,score+.1*near,-1.e9).argmax(1)
    return np.where(close.any(1),best(close,city),np.where(regional.any(1),best(regional,d+city),k))
def arms34(ds):
    src=cohort7(ds)
    names=geoinfo(ds).named
    inputs=lookup15(ds,src)
    fixed={};dynamic={}
    with np.load(F32/ds/'arms.npz') as z:
        assert str(z['model'])==ver32()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in range(4):
                s=visible(src,np.full(len(src.i),bool(a//2)),np.full(len(src.i),bool(a%2)))
                k=np.where(raw[a]>=14,raw[a]-14,raw[a])
                j=region34(s,k,names)
                t[a]=refine(src,s,j,inputs)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run34(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F34,arms34,ver34())
    finally:boot.load7=old
    with np.load(F32/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F34/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F34)
if __name__=='__main__':
    print(ver34(),flush=True)
    for ds in sys.argv[1:]:run34(ds)
