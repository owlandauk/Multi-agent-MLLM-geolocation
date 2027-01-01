"""Audit masked observations, budgets, and an alternative five-draw baseline."""
from copy import deepcopy
from confirm7 import ALL, load7, view, choose, FOLDER, stamp, routes, center
from report_values import results
import numpy as np


def audit(name):
    b = load7(name)
    i = b.i
    k = choose(view(b))
    y = results(name)
    assert np.allclose((b.hit[i,k]-b.med).mean(0)*100, y['B11'][0])
    assert not np.any((k==8) | ((k==7)&~b.v) | ((k>=9)&~b.paid))
    with np.load(FOLDER/name/'arms.npz') as z:
        assert str(z['model']) == stamp()
        assert np.array_equal(k, z['tB11'][2*b.v+b.paid,i])
        for key in z['dkeys']:
            q, n = z['q'+key], z['n'+key]
            mask = routes(b,q,n)
            assert (mask//2).sum()==b.vlim and (mask%2).sum()==b.nlim
            n[i,1-mask//2]=1e8
            assert np.array_equal(routes(b,q,n),mask)
            selected = z['t'+key][mask,i]
            assert not np.any((selected==8) | ((selected==7)&(mask<2)) |
                              ((selected>=9)&(mask%2==0)))
    # With the routing fixed, destroy all comparison outputs, labels and
    # unavailable evidence before recomputing the terminal action.
    x = deepcopy(b)
    x.gt=x.hit=x.med=x.ref=x.seven=x.P=None
    hidden = np.zeros_like(x.spec)
    hidden[~x.v,7]=True
    hidden[~x.paid,9:]=True
    x.D[hidden[:,None,:]|hidden[:,:,None]]=-123
    x.H[hidden]=-999
    x.H[~x.v]=-999
    x.co[hidden]=0
    x.spec[hidden]=~x.spec[hidden]
    x.street[~x.v]=~x.street[~x.v]
    x.init[np.arange(4)[:,None]!=(2*x.v+x.paid)]=8
    assert np.array_equal(k,choose(view(x)))
    # Exclude greedy for the alternative consensus. Use project tie handling.
    medoid=center.__globals__['medoid']
    def index(row):
        pts=[tuple(p) for p in row[1:6] if np.isfinite(p).all()]
        if not pts:return 8
        pick=medoid(pts)
        return next(j for j in range(1,6) if tuple(row[j])==pick)
    five=np.array([index(row) for row in b.P])
    print(name,'passed; vs 7B five draws', (b.hit[i,k]-b.hit[i,five]).sum(0))
    paired_five(b,five,y)


def paired_five(b, five, y):
    """Match the bootstrap7.run draws, including their rerouted predictions."""
    _,group=np.unique(b.group,return_inverse=True)
    ng=int(group.max()+1)
    rng=np.random.default_rng(30001228)
    n=len(b.i)
    change=np.zeros((ng,11),dtype=np.int64)
    np.add.at(change,group,np.column_stack([np.ones(n,int),b.hit[b.i,five]-b.med,b.seven-b.med]))
    alt=np.zeros_like(y['7'])
    for j in range(1,len(alt)):
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)
        total=m@change
        acc=100*total[1:]/total[0]
        assert np.allclose(acc[5:],y['7'][j])
        alt[j]=acc[:5]
    for v in [alt,np.maximum(alt,y['7'])]:
        print('joint with 8B',np.mean((y['B11'][1:]-np.maximum(0,v[1:])).min(1)>1.e-9))


if __name__=='__main__':
    for ds in ALL:
        audit(ds)


