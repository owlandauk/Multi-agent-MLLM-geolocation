"""Frozen context correction from local and country concentration estimates."""
from sky import *
F21=DATA/'locked21'
def ver21():
    h=hashlib.sha256(ver19().encode())
    for module in ['sky','locked21']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def smooth21(b,s,k,sl=True,dst=True):
    finish,m,f,mat,z,old=terms(s,sl,dst)
    i,D=s.i,s.D
    n=(D[:,:6,:6]<750).sum(2)
    raw=np.stack([n>=4,n<=1],2).astype(float)
    hist=maps(b,s,750,raw)
    counts=raw[s.ok[:,:6]].mean(0)
    rate=counts[0]/counts.sum().clip(1e-10)
    total=hist.sum(2)
    local=(hist[:,:,0]-rate*total)/(total+30)
    def adjust(weight):
        delta=(mat*np.expm1(weight[:,None])).sum(2)
        return finish(f+delta,m+.5*delta)
    j=adjust(.5*local+.25*correction(s,750,sl))
    use=(D[i,j,k]>2500)&(D[i,j,old]>200)
    v=adjust(.5*local)
    change=(D[i,v,k]>200)&(D[i,v,k]<=2500)&(D[i,v,old]>200)&~s.spec[:,7]
    return np.where(use,j,np.where(change,v,k))
def branch21(b,t,sl,dst):
    return np.stack([smooth21(b,visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2))),t[j],sl,dst)
                     for j in range(4)])
def arms21(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    dynamic={};fixed={}
    with np.load(F19/name/'arms.npz') as z:
        assert str(z['model'])==ver19()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            raw=z['t'+tag+'1']
            base=np.where(raw>=14,raw-14,raw)
            t=enhanced(b,branch21(b,base,s,d),inputs)
            for key in [tag+'1',tag+'0']:
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def run21(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F21,arms21,ver21())
    finally:boot.load7=old
    with np.load(F19/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F21/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F21)
if __name__=='__main__':
    print(ver21(),flush=True)
    for ds in sys.argv[1:]:run21(ds)
