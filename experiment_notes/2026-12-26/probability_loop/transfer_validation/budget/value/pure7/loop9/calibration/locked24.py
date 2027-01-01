"""Reproduce the price-uncertainty control with all eight factorial cells."""
from locked22 import *
F24=DATA/'locked24'
def ver24():
    return hashlib.sha256(ver22().encode()+Path(__file__).read_bytes()).hexdigest()
def arms24(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    fixed={};dynamic={}
    with np.load(F21/name/'arms.npz') as z:
        assert str(z['model'])==ver21()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=z['t'+tag+'1']
            q,now,n=route22(b,post,u,s,d)
            assert np.array_equal(now,z['q'+tag+'0']) and np.array_equal(n,z['n'+tag+'1'])
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if s*d:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['previous']=z['q111'],z['n111'],t
    return fixed,dynamic
def run24(ds):
    orig=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F24,arms24,ver24())
    finally:boot.load7=orig
    def load(path):
        with np.load(path/ds/'boot.npz') as f:return dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    x,y,z=map(load,[F21,F22,F24])
    assert np.array_equal(x['111'],z['previous']) and np.array_equal(y['oldterm'],z['111'])
    assert all(np.array_equal(x[k],z[k]) for k in ['110','010','000','100','simple','local'])
    results9(ds,F24)
if __name__=='__main__':
    print(ver24(),flush=True)
    for ds in sys.argv[1:]:run24(ds)
