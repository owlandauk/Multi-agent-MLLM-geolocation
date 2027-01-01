"""Reopen a long-distance decision on independent local corroboration."""
from locked15 import *
from locked13 import revise_table
F17=DATA/'locked17'
def ver17():
    return hashlib.sha256(ver15().encode()+Path(__file__).read_bytes()).hexdigest()
def corroborate17(s,k,names,sl=True,dst=True):
    finish,m,f,mat,z,old=terms(s,sl,dst)
    i,D=s.i,s.D
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    word=np.where(ok,names,'')
    # Only a valid geocode and a different direct name can support each other.
    fresh=(D[:,6:,:6]<=200)&(word[:,6:,None]!=word[:,None,:6])
    fresh&=(word[:,6:,None]!='')&(word[:,None,:6]!='')
    confidence=.5*fresh.any(2)
    extra=(mat[:,:,6:]*confidence[:,None]).sum(2)
    end=finish(f+extra,m+.5*extra)
    gate=(D[i,k,end]>2500)&(D[i,old,end]>200)&(confidence.max(1)>0)
    return np.where(gate,end,k)

def revised(b,t,names,sl=True,dst=True):
    return np.stack([corroborate17(visible(b,np.full(len(b.i),bool(j//2)),np.full(len(b.i),bool(j%2))),t[j],names,sl,dst)
                     for j in range(4)])
def arms17(name):
    b=cohort7(name)
    inputs=lookup15(name,b)
    names=geoinfo(name).named
    dynamic={};fixed={}
    with np.load(F13/name/'arms.npz') as z:
        assert str(z['model'])==ver13()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=enhanced(b,revised(b,z['t'+tag+'1'],names,s,d),inputs)
            for key in [tag+'1',tag+'0']:
                dynamic[key]=z['q'+key],z['n'+key],t
            if s*d:
                fixed['local']=z['qlocal'],t
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=z['qonlyplan'],z['nonlyplan'],z['tonlyplan']
                dynamic['previous']=z['q111'],z['n111'],enhanced(b,z['t111'],inputs)
    return fixed,dynamic
def run17(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F17,arms17,ver17())
    finally:boot.load7=old
    with np.load(F15/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F17/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F17)
if __name__=='__main__':
    print(ver17(),flush=True)
    for ds in sys.argv[1:]:run17(ds)
