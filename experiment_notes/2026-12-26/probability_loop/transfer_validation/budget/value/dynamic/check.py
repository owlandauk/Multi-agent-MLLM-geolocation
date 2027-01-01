"""Finite solver, counterfactual visibility, budget and paired-replay checks."""
from replan import *
from itertools import product
from copy import deepcopy

def enumeration(b):
    p=calibrate_v(b,upfront(b),grouped=False)
    m=model(b,p,post=True)
    # Exhaustive terminal actions for observing a candidate novel location
    # (accept or reject in each of the three distance bands).
    masks=np.array([[1,*d] for d in product((0,1),repeat=3)])
    # Exhaustive maps z -> X/stop (only three V symbols allow a new purchase).
    choices=np.array([[0,0,0,*d] for d in product((0,1),repeat=3)])
    for i in np.linspace(0,len(p)-1,70,dtype=int):
        before=(p[i]@b.stats[i,:,27:31])
        q0=max(masks@before) if b.eligible[i,0] else 0
        after=(b.stats[i,:,35:39]@masks.T).max(1)
        expected=(b.stats[i,:,16]+choices*(after-.01))@p[i]
        assert np.isclose(m.q[i],expected.max()-max(0,q0-.01))
        assert np.isclose(m.myopic[i],expected[0])
        assert np.isclose(m.x[i,0],q0)
        assert np.isclose(m.x[i,1],after[b.z[i]])
    assert np.allclose(b.stats[:,:,23:27].sum(-1),1)
    assert np.allclose(b.stats[:,:,31:35].sum(-1),1)
    for start,j in [(27,14),(35,15)]:
        assert np.allclose(b.stats[:,:,start:start+4].sum(-1),b.stats[:,:,j])

def visibility(b):
    for method in ('bellman','one','strong'):
        a=route(b,method,get_ids=True)
        v=a//2==1;x=a%2==1
        assert v.sum()==b.vquota and x.sum()==b.limit
        broken=deepcopy(b)
        broken.out.fill(0);broken.med.fill(0);broken.sites.fill(0)
        broken.z[~v]=(broken.z[~v]+3)%6
        broken.ranks[~v,1]=1.e6
        broken.eligible[~v,1]=~b.eligible[~v,1]
        broken.prior[~v,1]=1.e6
        # Hide observations behind all unexecuted X actions and paths.
        broken.actual.fill(np.nan)
        broken.actual[x,6*v[x].astype(int)+5]=b.actual[x,6*v[x].astype(int)+5]
        assert np.array_equal(a,route(broken,method,get_ids=True))
        # No X response is available before its scheduled acquisition.
        before=route(b,method,'fixed',get_ids=True)
        broken=deepcopy(b)
        broken.actual.fill(np.nan)
        assert np.array_equal(before,route(broken,method,'fixed',get_ids=True))
    pilot=upfront(b)
    broken=deepcopy(b)
    broken.z[~pilot]=(b.z[~pilot]+2)%6
    assert np.array_equal(calibrate_v(b,pilot,grouped=False),calibrate_v(broken,pilot,grouped=False))
    act=actions(b,b.vscore,b.ranks[:,:,0])
    x=act%2==1
    v=act//2
    t=b.actual[b.i,6*v+5]
    probs=forecasts(b,v,x,5,t)
    for j in range(5):
        cut=(b.tieid%5>=j)
        corrupt=forecasts(b,v,x,5,np.where(cut,1-t,t))
        assert np.array_equal(corrupt[x&(b.tieid%5==j)],probs[x&(b.tieid%5==j)])

def paired(name):
    for c in COMB:
        b=read(name,c)
        if c=='345':
            enumeration(b)
            visibility(b)
        with np.load(RESULT/name/(c+'.npz')) as file:
            assert str(file['version'])==signature()
            d=file['d']
        assert d.shape==(4001,len(NAMES),5)
        assert np.allclose(point(b),d[0,:8])
        for method,k in [('bellman',0),('one',1),('strong',5)]:
            assert np.allclose(route(b,method,'fixed')*100/len(b.i),d[0,k])
        assert np.array_equal(b.eligible[:,1],b.z>=3)
        assert not np.any(b.sites[:2]==7) and not np.any(b.sites[::2]==8)
    print(name,'passed')

if __name__=='__main__':
    for name in COHORTS:paired(name)
