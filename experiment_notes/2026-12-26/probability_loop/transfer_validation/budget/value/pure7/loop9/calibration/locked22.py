"""Average continuation over uncertain name-query prices. Local coverage safeguard."""
from locked21 import *
F22=DATA/'locked22'
def ver22():
    return hashlib.sha256(ver21().encode()+Path(__file__).read_bytes()).hexdigest()

def route22(b,p,u,sl=True,dst=True):
    _,today,n=route12(b,p,u,sl,dst)
    skip=n[:,0]
    later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    price=.5+.25*selector(b,p)['agree']
    # Pilot is already paid. Use Bernoulli variance as a bounded half-width,
    # widest when the hierarchy is equally likely to be coarse or specific.
    c=(~b.spec[first_wave(b),7]).mean()
    width=max(c*(1-c),1.e-6)
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    cont=(p*option(later-price[:,None])).sum(1)-option(skip-price)
    return today+.2*cont,today,n

def cover22(s,k):
    i,D,a=s.i,s.D,s.a
    x,y=D[i,k,:6],D[i,a,:6]
    def delta(r):return (y<=r).sum(1)-(x<=r).sum(1)
    gap=D[i,k,a]
    use=(gap>25)&(gap<=200)&s.ok[i,a]&~s.spec[:,7]
    gain=delta(200)
    return np.where(use&(gain>0)&(gain+delta(25)+delta(750)>0),a,k)

def terminal22(b,raw,inputs):
    result=[]
    for j in range(4):
        s=visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2)))
        k=np.where(raw[j]>=14,raw[j]-14,raw[j])
        result.append(refine(b,s,cover22(s,k),inputs))
    return np.stack(result)

def arms22(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    p,u,_=forecast(name)
    post=updated(b,p)
    dynamic={};fixed={}
    with np.load(F21/name/'arms.npz') as z:
        assert str(z['model'])==ver21()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            raw=z['t'+tag+'1']
            t=terminal22(b,raw,inputs)
            q,now,n=route22(b,post,u,s,d)
            assert np.array_equal(now,z['q'+tag+'0']) and np.array_equal(n,z['n'+tag+'1'])
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=q,n,z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],raw
                dynamic['oldplan']=z['q111'],z['n111'],t
                dynamic['oldterm']=q,n,raw
    return fixed,dynamic
def run22(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F22,arms22,ver22())
    finally:boot.load7=old
    with np.load(F21/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F22/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F22)
if __name__=='__main__':
    print(ver22(),flush=True)
    for ds in sys.argv[1:]:run22(ds)
