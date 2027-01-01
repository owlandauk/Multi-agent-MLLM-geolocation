"""Conservative conditional value of V from observed pilot decisions."""
from locked28 import *
from retrieve31 import features31,nearest31
F32=DATA/'locked32'
def ver32():
    h=hashlib.sha256(ver28().encode())
    for module in ['locked32','retrieve31']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def neighbors32(b,words):
    mask=first_wave(b)
    empty=np.zeros_like(mask)
    features=features31(b,visible(b,empty,empty),words[:,:6])
    near,sim=nearest31(features,mask)
    assert np.all(mask[near]) and not np.any(near==b.i[:,None])
    return mask,near,sim**4
def route32(b,t,p,u,cache,sl=True,dst=True):
    mask,near,weight=cache
    i=b.i[mask]
    # The pilot has purchased V but no N. Compare these two permissible
    # terminals at the level of the underlying observed region, before snapping.
    x=t[0,i];y=t[2,i]
    x=np.where(x>=14,x-14,x);y=np.where(y>=14,y-14,y)
    assert (x<=6).all() and (y<=7).all()
    gap=b.D[i,x,y]
    precise=(gap<=200)&b.text[i,7]&b.spec[i,7]
    outcome=precise.astype(float)-(gap>2500)
    signal=np.zeros(len(mask))
    signal[i]=outcome-outcome.mean()
    shift=(weight*signal[near]).sum(1)/(weight.sum(1)+8)
    q,now,n=route22(b,p,u,sl,dst)
    discount=.2*np.minimum(shift,0)
    return q+discount,now+discount,n
def arms32(ds):
    src=cohort7(ds)
    p,u,_=forecast(ds)
    p=updated(src,p)
    cache=neighbors32(src,geoinfo(ds).named)
    fixed={};dynamic={}
    with np.load(F28/ds/'arms.npz') as z:
        assert str(z['model'])==ver28()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            t=z['t'+tag+'1']
            q,now,n=route32(src,t,p,u,cache,sl,dst)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],n,t
                dynamic['previous']=z['q111'],z['n111'],t
    return fixed,dynamic
def run32(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F32,arms32,ver32())
    finally:boot.load7=old
    with np.load(F28/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F32/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F32)
if __name__=='__main__':
    print(ver32(),flush=True)
    for ds in sys.argv[1:]:run32(ds)
