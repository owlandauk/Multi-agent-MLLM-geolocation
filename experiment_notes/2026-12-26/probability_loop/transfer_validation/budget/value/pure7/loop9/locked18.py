from waves18 import *
F18=DATA/'locked18'
def ver18():
    return hashlib.sha256(ver17().encode()+Path(__file__).with_name('waves18.py').read_bytes()+Path(__file__).read_bytes()).hexdigest()
def route18(b,p,u,sl=True,dst=True,policy='full'):
    return waves(b,p,u,sl,dst,policy,(.625,.75),'fresh')
def arms18(name):
    b=cohort7(name)
    p,u,_=forecast(name)
    dynamic={};fixed={}
    with np.load(F17/name/'arms.npz') as z:
        assert str(z['model'])==ver17()
        for key in ('local','five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=z['t'+tag+'1']
            for bit,policy in [('0','myopic'),('1','full')]:
                q,n,paid,post=route18(b,p,u,s,d,policy)
                dynamic[tag+bit]=q,n,t
                assert np.all((q>3)==paid)
            if s*d:
                dynamic['simple']=z['qsimple'],z['nsimple'],t
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['previous']=z['q111'],z['n111'],t
    return fixed,dynamic

def verify_purchases(name):
    b=cohort7(name)
    with np.load(F18/name/'arms.npz') as z:
        masks=np.stack([z['q'+k]>3 for k in z['dkeys']],1)
    ng,g=np.unique(b.group,return_inverse=True)
    pop=np.zeros((len(ng),masks.shape[1]+1),int)
    np.add.at(pop,g,np.column_stack([np.ones(len(g),int),masks]))
    rng=np.random.default_rng(30001228)
    for it in range(4000):
        m=np.bincount(rng.integers(len(ng),size=len(ng)),minlength=len(ng))
        sizes=m@pop
        assert np.all(sizes[1:]<=round(b.vlim*int(sizes[0])/len(g)))
def run18(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F18,arms18,ver18())
    finally:boot.load7=old
    verify_purchases(ds)
    with np.load(F17/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F18/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F18)
if __name__=='__main__':
    print(ver18(),flush=True)
    for ds in sys.argv[1:]:run18(ds)
