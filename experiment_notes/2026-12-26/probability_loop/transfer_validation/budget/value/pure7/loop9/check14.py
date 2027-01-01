from locked14 import *
from copy import deepcopy
def report(ds):
    with np.load(F14/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    b=cohort7(ds)
    print(ds)
    for k in ['C11','111','local','110','simple','onlyplan']:
        t=z[k]
        d=t-np.maximum(0,z['five'])
        print(k,round(np.mean(d[1:].min(1)>1.e-9),4),np.rint((t[0]-z['C11'][0])*len(b.i)/100).astype(int),round((t[0]-z['C11'][0]).mean(),4))
    for k in ['']:
        eff=[np.mean([z[k+v[:m]+'1'+v[m:]]-z[k+v[:m]+'0'+v[m:]] for v in ['00','01','10','11']],0) for m in range(3)]
        print(k,'factor',np.round([x[0].mean() for x in eff],4))
    print('vs greedy, vs fixed, vs C',*[metric(z['111']-z[k]) for k in ['110','local','C11']])
def audit(ds):
    b=cohort7(ds)
    with np.load(F14/ds/'arms.npz') as z:
        assert str(z['model'])==ver14()
        m=routes(b,z['q111'],z['n111'])
        k=z['t111'][m,b.i]
    x=deepcopy(b)
    x.hit=x.gt=x.med=x.ref=x.seven=x.q=None
    hidden=np.zeros_like(x.spec)
    hidden[m<2,7]=True
    hidden[m%2==0,9:]=True
    x.D[hidden[:,None,:]|hidden[:,:,None]]=-123
    x.H[hidden]=0;x.H[m<2]=0
    x.co[hidden]=0
    x.spec[hidden]=~x.spec[hidden]
    x.street[m<2]=~x.street[m<2]
    x.text[hidden]=~x.text[hidden]
    x.conf[m<2]=999
    x.P[hidden]=999
    for j in range(4):x.init[j,(m&j)!=j]=8
    p,u,_=forecast(ds)
    _,r=predictive(x,ds); q,now,n=route14(x,updated(x,p),u,r)
    assert np.array_equal(m,routes(x,q,n))
    # Evaluate counterfactual rows only under branches that are visible.
    t=np.stack([final(x,visible(x,(m>=2)&v,(m%2==1)&n)) for v,n in product([False,True],repeat=2)])
    assert np.array_equal(t[m,b.i],table(ds)[m,b.i])
    # Each branch estimates batch frequency using only the first-stage seven predictions.
    assert np.array_equal(k,revise13(visible(x,m>=2,m%2==1),restore(x,t)[m,b.i]))
    print(ds,'mask audit passed',flush=True)
if __name__=='__main__':
    for ds in ALL:
        if 'audit' in sys.argv:audit(ds)
        else:report(ds)
