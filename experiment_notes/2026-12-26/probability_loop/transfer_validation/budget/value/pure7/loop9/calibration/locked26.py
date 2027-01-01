"""Only add a localization premium if a specific, named V response is more
probable than a coarse or unspecified reply. Retain the full N option value."""
from locked24 import *
F26=DATA/'locked26'
def ver26():
    return hashlib.sha256(ver24().encode()+Path(__file__).read_bytes()).hexdigest()
def route26(b,p,u,sl=True,dst=True):
    q,now,n=route22(b,p,u,sl,dst)
    simple=immediate(b,sl,dst)+5*first_wave(b)
    mass=p[:,2:].sum(1)
    reliability=np.maximum(0.,2*mass-1)
    today=simple+reliability*(now-simple)
    return today+(q-now),today,n

def arms26(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    fixed={};dynamic={}
    with np.load(F24/name/'arms.npz') as z:
        assert str(z['model'])==ver24()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=z['t'+tag+'1']
            q,now,n=route26(b,post,u,s,d)
            assert np.array_equal(n,z['n'+tag+'1'])
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if s*d:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],t
    return fixed,dynamic
def run26(ds):
    orig=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F26,arms26,ver26())
    finally:boot.load7=orig
    def load(path):
        with np.load(path/ds/'boot.npz') as f:return dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    x,z=map(load,[F24,F26])
    assert np.array_equal(x['111'],z['previous'])
    assert all(np.array_equal(x[k],z[k]) for k in ['simple','local','C11','five'])
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(cohort7(ds).i)/100).astype(int))
    results9(ds,F26)
if __name__=='__main__':
    print(ver26(),flush=True)
    for ds in sys.argv[1:]:run26(ds)
