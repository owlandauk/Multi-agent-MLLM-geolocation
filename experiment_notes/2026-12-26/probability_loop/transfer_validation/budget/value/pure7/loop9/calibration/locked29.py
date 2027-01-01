"""Regional evidence at 25--200 km with direct coverage safeguards."""
from locked28 import *
F29=DATA/'locked29'
def ver29():
    return hashlib.sha256(ver28().encode()+Path(__file__).read_bytes()).hexdigest()
def inner29(s,k,names):
    i,D=s.i,s.D
    valid=s.spec.copy()
    valid[:,:6]=True
    valid&=s.ok
    w=np.where(valid,names,'')
    word=w!=''
    eq=(w[:,:,None]==w[:,None])&word[:,None]
    same=eq&(s.cc[:,:,None]==s.cc[:,None])
    rep=same.sum(2)
    _,code=np.unique(w,return_inverse=True)
    code=code.reshape(w.shape)
    hist=np.bincount(code[:,:7].ravel(),minlength=int(code.max())+1)
    freq=hist[code]-eq[:,:,:7].sum(2)
    rarity=np.log1p(len(i)/(10+freq))*word
    near=(D<=200)&word[:,None]
    unique=(near.astype(float)@np.divide(1.,rep.clip(1))[:,:,None])[:,:,0]
    diag=D[i,k]
    domain=(w!=w[i,k,None])&valid&word&(s.cc!=0)
    same=s.cc==s.cc[i,k,None]
    delta=rarity-rarity[i,k,None]
    votes=(D[:,:,:6]<=200).sum(2)
    extra=(D[:,:,:6]<=750).sum(2)-(D[i,k,:6]<=750).sum(1,keepdims=True)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    safe=~((D[i,k,None]<=2500)&(D>2500)&valid[:,None]).any(2)
    fresh=unique-unique[i,k,None]
    guard=domain&(diag>25)&(diag<=200)&~protect[:,None]&same&(fresh>=.99)&(votes>=2)&(extra>=0)&safe
    j=np.where(guard,fresh+.25*delta,-1e8).argmax(1)
    retained=(D[i,j,:6]<=25).sum(1)>=(D[i,k,:6]<=25).sum(1)
    return np.where(guard[i,j]&(k==6)&retained,j,k)
def arms29(ds):
    src=cohort7(ds)
    names=geoinfo(ds).named
    inputs=lookup15(ds,src)
    fixed={};dynamic={}
    with np.load(F28/ds/'arms.npz') as z:
        assert str(z['model'])==ver28()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in range(4):
                s=visible(src,np.full(len(src.i),bool(a//2)),np.full(len(src.i),bool(a%2)))
                k=np.where(raw[a]>=14,raw[a]-14,raw[a])
                j=inner29(s,k,names)
                t[a]=refine(src,s,j,inputs)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run29(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F29,arms29,ver29())
    finally:boot.load7=old
    with np.load(F28/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F29/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F29)
if __name__=='__main__':
    print(ver29(),flush=True)
    for ds in sys.argv[1:]:run29(ds)
