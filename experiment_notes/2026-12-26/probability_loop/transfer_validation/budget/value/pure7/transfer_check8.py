"""Measure true cohort slices with the parent cohort's priors and action masks."""
from lock8 import *
from copy import deepcopy

def verify(ds):
    b=cohort7(ds)
    with np.load(NEW/ds/'arms.npz') as z:
        assert str(z['model'])==version()
        q,n=z['q111'],z['n111']
        r=routes(b,q,n)
        v,names=r>=2,r%2==1
        output=z['t111'][r,b.i]
        fixed=z['tC11'][2*b.v+b.paid,b.i]
    x=deepcopy(b)
    x.hit=x.gt=x.med=x.P=x.seven=x.ref=None
    hidden=np.zeros_like(x.spec)
    hidden[~v,7]=True
    hidden[~names,9:]=True
    x.D[hidden[:,None,:]|hidden[:,:,None]]=-123
    x.H[hidden]=0
    x.H[~v]=0
    x.co[hidden]=0
    x.spec[hidden]=~x.spec[hidden]
    x.street[~v]=~x.street[~v]
    x.text[hidden]=~x.text[hidden]
    x.conf[~v]=999
    x.init[np.arange(4)[:,None]!=r]=8
    p,u,_=forecast(ds)
    q2,now,n2=route7(x,updated(x,p),u)
    assert np.array_equal(q2,q)
    assert np.array_equal(r,routes(b,q2,n2))
    assert np.array_equal(output,decide(visible(x,v,names)))
    assert np.array_equal(fixed,decide(visible(b)))
    print('passed',ds)
    return b,{'C':fixed,'P':output,'B':choose(view(b))},r

def subset():
    b,pred,r=verify('complete')
    for ds in ('remaining','disjoint'):
        y=cohort7(ds)
        j=np.argsort(b.tie)[np.searchsorted(np.sort(b.tie),y.tie)]
        assert np.array_equal(b.group[j],y.group)
        assert np.array_equal(b.med[j],y.med)
        for tag,k in pred.items():
            hits=y.hit[y.i,k[j]].astype(int)
            delta=np.column_stack([hits-y.med,hits-y.hit[y.i,five_medoid(y)]])
            _,g=np.unique(y.group,return_inverse=True)
            a=np.zeros((g.max()+1,10),int)
            np.add.at(a,g,delta)
            ng=len(a)
            rng=np.random.default_rng(30001228)
            t=np.array([np.bincount(rng.integers(ng,size=ng),minlength=ng)@a for _ in range(4000)])
            print(ds,tag,delta.sum(0),np.mean(t.min(1)>0),np.percentile(t[:,4],[2.5,97.5]))
if __name__=='__main__':
    for ds in ALL:
        if ds!='complete':verify(ds)
    subset()
