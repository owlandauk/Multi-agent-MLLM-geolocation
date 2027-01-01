"""Allow both positive and negative pilot updates when the prior and pilot do not both predict informative observations."""
from locked32 import *
F35=DATA/'locked35'
def ver35():
    return hashlib.sha256(ver32().encode()+Path(__file__).read_bytes()).hexdigest()
def route35(b,t,p,u,cache,sl=True,dst=True):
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
    discount=.2*shift*(1-selector(b,p)['agree'])
    return q+discount,now+discount,n
def arms35(ds):
    src=cohort7(ds)
    p,u,_=forecast(ds)
    p=updated(src,p)
    cache=neighbors32(src,geoinfo(ds).named)
    fixed={};dynamic={}
    with np.load(F32/ds/'arms.npz') as z:
        assert str(z['model'])==ver32()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            t=z['t'+tag+'1']
            q,now,n=route35(src,t,p,u,cache,sl,dst)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],n,t
                dynamic['previous']=z['q111'],z['n111'],t
                dynamic['onlynow']=now,n,z['tC11']
                dynamic['onlysimple']=z['qsimple'],n,z['tC11']
    return fixed,dynamic
def run35(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F35,arms35,ver35())
    finally:boot.load7=old
    with np.load(F32/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F35/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F35)
if __name__=='__main__':
    print(ver35(),flush=True)
    for ds in sys.argv[1:]:run35(ds)
