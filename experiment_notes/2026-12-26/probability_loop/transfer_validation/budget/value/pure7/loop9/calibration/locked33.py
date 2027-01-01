"""Limit joint regional support by unique names on the weaker channel."""
from locked32 import *
F33=DATA/'locked33'
def ver33():
    return hashlib.sha256(ver32().encode()+Path(__file__).read_bytes()).hexdigest()
def boost33(s,k,names,sl=True,dst=True):
    i,D=s.i,s.D
    finish,m,f,mat,z,old=terms(s,sl,dst)
    word=np.where(z[4],names,'')
    same=(word[:,:,None]==word[:,None])&(s.cc[:,:,None]==s.cc[:,None])
    mass=(word!='')/same.sum(2).clip(1)
    def shared(r):
        region=D<=r
        left=(region[:,:,:9]@mass[:,:9,None])[:,:,0]
        right=(region[:,:,9:]@mass[:,9:,None])[:,:,0]
        return np.minimum(left,right)
    def redirect(gain,primary):
        j=finish(f+gain,m+.5*gain)
        gap=D[i,k,j]
        protect=s.spec[:,7]&(D[i,k,7]<200)
        ok=((gap<=2500)&~protect) if primary else (k==6)
        return np.where(s.n&ok&(gap>200)&(D[i,j,old]>200),j,k)
    zone=shared(750)
    local=redirect(zone+shared(2500),True)
    address=redirect(zone,False)
    result=np.where(local==k,address,local)
    return result
def arms33(ds):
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
            for a in (1,3):
                s=visible(src,np.full(len(src.i),bool(a//2)),np.full(len(src.i),bool(a%2)))
                k=np.where(raw[a]>=14,raw[a]-14,raw[a])
                j=boost33(s,k,names,sl,dst)
                t[a]=refine(src,s,j,inputs)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run33(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F33,arms33,ver33())
    finally:boot.load7=old
    with np.load(F32/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F33/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F33)
if __name__=='__main__':
    print(ver33(),flush=True)
    for ds in sys.argv[1:]:run33(ds)
