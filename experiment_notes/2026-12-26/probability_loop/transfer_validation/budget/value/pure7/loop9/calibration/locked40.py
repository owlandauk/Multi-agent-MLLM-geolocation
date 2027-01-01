"""Conservative lower margin when two immediate estimates straddle the budget cutoff."""
from locked37 import *
F40=DATA/'locked40'
def ver40():
    return hashlib.sha256(ver37().encode()+Path(__file__).read_bytes()).hexdigest()
def route40(b,t,p,u,cache,sl=True,dst=True):
    q,now,n=route35(b,t,p,u,cache,sl,dst)
    pilot=first_wave(b)
    z=obs(b)[pilot]
    # Keep the pilot-informed estimate if informative replies dominate the pilot.
    if 2*(z>=2).sum()-len(z)>1.96*np.sqrt(len(z)):
        return q,now,n
    def center(v):
        j=len(b.i)-int(b.vlim)
        return v-np.partition(v,j)[j]
    x=center(immediate(b,sl,dst)+5*pilot)
    y=center(now)
    # Closest point to zero in the interval between the two immediate margins.
    # An interval containing zero leaves the decision to the option value.
    robust=np.maximum(np.minimum(x,y),0)+np.minimum(np.maximum(x,y),0)
    return robust+(q-now),robust,n
def arms40(ds):
    src=cohort7(ds)
    p,u,_=forecast(ds)
    post=updated(src,p)
    cache=neighbors32(src,geoinfo(ds).named)
    fixed={};dynamic={}
    with np.load(F35/ds/'arms.npz') as prev,np.load(F37/ds/'arms.npz') as z:
        assert str(prev['model'])==ver35() and str(z['model'])==ver37()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            t=z['t'+tag+'1']
            pilot=prev['t'+tag+'1']
            q,now,n=route40(src,pilot,post,u,cache,sl,dst)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],n,t
                dynamic['previous']=z['q111'],z['n111'],t
                dynamic['onlynow']=now,n,z['tC11']
                dynamic['onlysimple']=z['qsimple'],n,z['tC11']
    return fixed,dynamic
def run40(ds):
    old=boot.load7
    try:
        boot.load7=scoring37
        export37(ds,F40,arms40,ver40())
    finally:boot.load7=old
    with np.load(F37/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F40/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F40)
if __name__=='__main__':
    print(ver40(),flush=True)
    for ds in sys.argv[1:]:run40(ds)
