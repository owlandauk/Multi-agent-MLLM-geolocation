from locked15 import *
from copy import deepcopy
def check15(ds):
    src=cohort7(ds)
    b=scoring(ds)
    with np.load(F15/ds/'arms.npz') as z:
        assert str(z['model'])==ver15()
        q,n=z['q111'],z['n111']
        m=routes(b,q,n)
        actual=z['t111'][m,b.i]
    with np.load(F13/ds/'arms.npz') as z:
        assert np.array_equal(m,routes(src,z['q111'],z['n111']))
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
    inputs=lookup15(ds,x)
    result=refine(x,visible(x,m>=2,m%2==1),k,inputs)
    assert np.array_equal(result,actual)
    changed=k!=actual
    assert np.all(k[changed]<6)
    points=b.P[b.i,k].copy()
    points[changed]=inputs[1][b.i[changed],k[changed]]
    assert np.all(np.isfinite(points[changed]))
    assert np.all(geo(points[changed],b.P[b.i[changed],k[changed]])<=200)
    valid=geo(points,b.gt)[:,None]<=RADII
    assert np.array_equal(valid,b.hit[b.i,actual])
    print(ds,'coordinate checks passed',changed.sum(),np.round(valid.mean(0)*100,3),flush=True)
if __name__=='__main__':
    for ds in ALL:check15(ds)
