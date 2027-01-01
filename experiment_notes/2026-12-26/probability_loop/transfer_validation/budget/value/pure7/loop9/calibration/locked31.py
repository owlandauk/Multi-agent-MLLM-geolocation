"""Estimate response-type likelihood shifts from first-wave neighbors.
Only the six direct draws enter the neighbor search. G and V are never
used as neighbor features. Future N priorities depend on V only if bought.
"""
from locked28 import *
from retrieve31 import features31,nearest31
F31=DATA/'locked31'
def ver31():
    h=hashlib.sha256(ver28().encode())
    for module in ['locked31','retrieve31']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def posterior31(b,words,p):
    mask=first_wave(b)
    z=np.zeros_like(p)
    z[mask]=np.eye(8)[obs(b)[mask]]
    empty=np.zeros_like(mask)
    s=visible(b,empty,empty)
    mat=features31(b,s,words[:,:6])
    near,sim=nearest31(mat,mask)
    assert np.all(mask[near]) and not np.any(near==b.i[:,None])
    weight=sim**4
    empirical=(weight[:,None]@z[near])[:,0]
    expected=(weight[:,None]@p[near])[:,0]
    post=p*(empirical+1)/(expected+1)
    return post/post.sum(1,keepdims=True)
def route31(b,p,u,post,sl=True,dst=True):
    _,now,n=route22(b,p,u,sl,dst)
    skip=n[:,0]
    # Discount repeated observations when neighboring replies make them
    # more predictable. The ratio is bounded in [-1,1].
    change=(post-p)/(post+p).clip(1.e-5)
    later=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])*(1.-.25*change)
    price=.5+.25*selector(b,p)['agree']
    c=(~b.spec[first_wave(b),7]).mean()
    width=max(c*(1-c),1.e-6)
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    cont=(post*option(later-price[:,None])).sum(1)-option(skip-price)
    return now+.2*cont,now,np.column_stack([skip,later[b.i,obs(b)]])
def arms31(ds):
    src=cohort7(ds)
    p,u,_=forecast(ds)
    p=updated(src,p)
    post=posterior31(src,geoinfo(ds).named[:,:6],p)
    fixed={};dynamic={}
    with np.load(F28/ds/'arms.npz') as z:
        assert str(z['model'])==ver28()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            t=z['t'+tag+'1']
            q,now,n=route31(src,p,u,post,sl,dst)
            assert np.array_equal(now,z['q'+tag+'0'])
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],n,t
                dynamic['previous']=z['q111'],z['n111'],t
                dynamic['oldfirst']=z['q111'],n,t
                dynamic['oldnext']=q,z['n111'],t
                dynamic['standard']=z['qsimple'],z['nsimple'],t
    return fixed,dynamic
def run31(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F31,arms31,ver31())
    finally:boot.load7=old
    with np.load(F28/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F31/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F31)
if __name__=='__main__':
    print(ver31(),flush=True)
    for ds in sys.argv[1:]:run31(ds)
