from locked34 import *
from copy import deepcopy
def check34(ds):
    src=cohort7(ds)
    b=scoring(ds)
    with np.load(F34/ds/'arms.npz') as z:
        assert str(z['model'])==ver34()
        q,n=z['q111'],z['n111']
        m=routes(b,q,n)
        actual=z['t111'][m,b.i]
    # V34 changes the terminal only. Reproduce the frozen V32 pilot.
    with np.load(F32/ds/'arms.npz') as z:
        assert str(z['model'])==ver32()
        assert np.array_equal(q,z['q111']) and np.array_equal(n,z['n111'])
        pilot_table=z['t111'].copy()
    with np.load(F13/ds/'arms.npz') as z:
        assert str(z['model'])==ver13()
        k=z['t111'][m,b.i]
    x=deepcopy(src)
    x.gt=x.hit=x.med=x.ref=x.seven=x.q=None
    hidden=np.zeros_like(x.spec)
    hidden[m<2,7]=True;hidden[m%2==0,9:]=True
    x.D[hidden[:,None,:]|hidden[:,:,None]]=-123
    x.H[hidden]=0;x.H[m<2]=0
    x.co[hidden]=0;x.spec[hidden]=~x.spec[hidden]
    x.street[m<2]=~x.street[m<2]
    x.text[hidden]=~x.text[hidden];x.conf[m<2]=999
    x.P[hidden]=999
    p,u,_=forecast(ds)
    def replay(y):
        t=pilot_table.copy()
        pilot=first_wave(y)
        t[1::2]=-123
        t[:,~pilot]=-123
        cache=neighbors32(y,geoinfo(ds).named[:,:6])
        return route32(y,t,updated(y,p),u,cache)
    qa,_,na=replay(x)
    assert np.array_equal(q,qa) and np.array_equal(m,routes(x,qa,na))
    y=deepcopy(x)
    unseen=~first_wave(y)
    y.spec[unseen,7]=~y.spec[unseen,7]
    y.text[unseen,7]=~y.text[unseen,7]
    y.D[unseen,7,:]=y.D[unseen,:,7]=-1
    y.conf[unseen]=999
    assert np.array_equal(q,replay(y)[0])
    inputs=lookup15(ds,x)
    s=visible(x,m>=2,m%2==1)
    names=geoinfo(ds).named.copy();names[hidden]='concealed'
    j=smooth21(x,s,lexical(s,corroborate17(s,k,names),names))
    j=distinct28(s,j,names)
    j=region34(s,j,names)
    result=refine(x,s,j,inputs)
    assert np.array_equal(result,actual)
    changed=j!=actual
    assert np.all(j[changed]<6)
    points=b.P[b.i,j].copy()
    points[changed]=inputs[1][b.i[changed],j[changed]]
    assert np.all(np.isfinite(points[changed]))
    assert np.all(geo(points[changed],b.P[b.i[changed],j[changed]])<=200)
    valid=geo(points,b.gt)[:,None]<=RADII
    assert np.array_equal(valid,b.hit[b.i,actual])
    print(ds,'passed; region changes',np.sum(k!=j),np.round(valid.mean(0)*100,3),flush=True)
if __name__=='__main__':
    for ds in ALL:check34(ds)
