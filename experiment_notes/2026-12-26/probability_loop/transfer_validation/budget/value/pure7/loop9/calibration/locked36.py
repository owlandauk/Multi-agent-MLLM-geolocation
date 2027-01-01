"""Retain the Bellman term, requiring a reliable pilot majority to add a response utility proxy."""
from locked35 import *
F36=DATA/'locked36'
def ver36():
    return hashlib.sha256(ver35().encode()+Path(__file__).read_bytes()).hexdigest()
def credible36(b):
    # Lower Wilson bound above one half, expressed as the score test at p=1/2.
    pilot=first_wave(b)
    z=obs(b)[pilot]
    return (2*(z>=2).sum()-len(z))>1.96*np.sqrt(len(z))
def route36(b,t,p,u,cache,sl=True,dst=True):
    q,now,n=route35(b,t,p,u,cache,sl,dst)
    if credible36(b):
        return q,now,n
    immediate_only=immediate(b,sl,dst)+5*first_wave(b)
    return immediate_only+(q-now),immediate_only,n
def arms36(ds):
    src=cohort7(ds)
    p,u,_=forecast(ds)
    p=updated(src,p)
    cache=neighbors32(src,geoinfo(ds).named)
    fixed={};dynamic={}
    with np.load(F35/ds/'arms.npz') as z:
        assert str(z['model'])==ver35()
        for key in ('five','C11','local'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            t=z['t'+tag+'1']
            q,now,n=route36(src,t,p,u,cache,sl,dst)
            dynamic[tag+'1']=q,n,t
            dynamic[tag+'0']=now,n,t
            if sl*dst:
                dynamic['onlyplan']=q,n,z['tC11']
                dynamic['simple']=z['qsimple'],n,t
                dynamic['previous']=z['q111'],z['n111'],t
                core=immediate(src,True,True)+5*first_wave(src)
                dynamic['option']=core+(q-now),n,t
                dynamic['onlynow']=now,n,z['tC11']
                dynamic['onlysimple']=z['qsimple'],n,z['tC11']
    return fixed,dynamic
def run36(ds):
    old=boot.load7
    try:
        boot.load7=scoring
        export15(ds,F36,arms36,ver36())
    finally:boot.load7=old
    with np.load(F35/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F36/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F36)
if __name__=='__main__':
    print(ver36(),flush=True)
    for ds in sys.argv[1:]:run36(ds)
