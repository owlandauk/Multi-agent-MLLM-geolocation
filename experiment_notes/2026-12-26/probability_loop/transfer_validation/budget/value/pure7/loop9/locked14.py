from held14 import *
F14=DATA/'locked14'
def ver14():
    h=hashlib.sha256(ver13().encode())
    for module in ['held14','locked14']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    for ds in DEV:h.update((DATA/(ds+'_held.npz')).read_bytes())
    return h.hexdigest()
def route14(b,p,u,r,sl=True,dst=True):
    _,now,n=route12(b,p,u,sl,dst)
    prior=n[:,0]
    cost=.5+.25*selector(b,p)['agree']
    value=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    # Small additive adjustment for signed predicted coverage gain on
    # a held-out reference draw, using only the three regional radii.
    later=value+.05*r[:,:,11]
    skip=prior+.05*(p*r[:,:,10]).sum(1)
    cont=(p*np.maximum(later-cost[:,None],0)).sum(1)-np.maximum(skip-cost,0)
    ranks=np.column_stack([skip,later[b.i,obs(b)]])
    return now+.2*cont,now,ranks
def arms14(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    _,r=predictive(b,name)
    dynamic={};fixed={}
    with np.load(F13/name/'arms.npz') as z:
        assert str(z['model'])==ver13()
        for key in ('local','five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for s,d in product([0,1],repeat=2):
            tag=str(s)+str(d)
            t=z['t'+tag+'1']
            q,now,n=route14(b,post,u,r,s,d)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if s*d:
                dynamic['simple']=immediate(b,1,1)+first_wave(b)*5,n,t
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['previous']=z['q111'],z['n111'],t
    return fixed,dynamic
def check14(ds):
    with np.load(F13/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F14/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F14)
if __name__=='__main__':
    print(ver14(),flush=True)
    for ds in sys.argv[1:]:
        export9(ds,F14,arms14,ver14())
        check14(ds)
