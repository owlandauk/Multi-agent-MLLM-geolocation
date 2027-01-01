"""Verify the finite-horizon reference by direct enumeration and archive replay."""
from dv_replay import *
from belief import update, backup


def solve(b):
    h=Horizon(b.D[:,:7,:7],b.city)
    initial=backup(h.prior,h.U,h.X)[0]
    price=np.partition(initial,-b.limit)[-b.limit]
    value,_=h.plan(price)
    myopic=backup(h.prior,h.U,h.V)[0]
    def decision(priority):
        v=pick(b,priority,np.ones(len(b.i),bool),b.vquota)
        dv=np.where(v[:,None],b.D[:,7,:7],1e6)
        score,stop,response,fixed,harm=h.decide(dv,v)
        x=pick(b,score,np.ones(len(b.i),bool),b.limit)
        assert v.sum()==b.vquota and x.sum()==b.limit
        dx=np.where(x[:,None],b.D[:,8,:7],1e6)
        obs=observed(dx,h.valid)
        choice=np.where(x,response[b.i,obs],stop)
        pred=b.hit[b.i,choice].copy()
        pred[h.empty]=0
        return pred
    pure=decision(value)
    single=decision(myopic)
    frozen(b)
    reuse=b.stop+select(b,b.orders['plan'])[:,None]*b.delta
    # Pure information ranking on the same eligible pool, using the same final point selection.
    q,*_=h.decide(b.f[0][:,7,:7],b.v)
    rank=b.stop+select(b,q)[:,None]*b.delta
    return np.stack([a-b.med for a in [pure,single,rank,reuse]]).mean(1)*100


def brute():
    b=setup('im2gps3k','345')
    h=Horizon(b.D[:100,:7,:7],b.city[:100])
    assert np.allclose(h.V.sum(2),1) and np.allclose(h.X.sum(2),1)
    for price in (0.,.04,1.):
        q,now=h.plan(price)
        assert q.min()>=-1e-10
        for j in range(len(q)):
            def recurse(p,stage):
                stop=max(h.U[j]@p)
                if stage==2:return stop
                L=[h.V[j],h.X[j]][stage]
                ask=-price if stage==1 else 0
                for l in L.T:
                    prob=p@l
                    if prob:ask+=prob*recurse(p*l/prob,stage+1)
                skip=recurse(p,stage+1)
                if stage==0:return ask-skip
                return max(ask,skip)
            assert np.isclose(q[j],recurse(h.prior[j],0))
    assert np.allclose(backup(h.prior,h.U,np.ones_like(h.X)/8)[0],0)
    print('Bellman recursion OK',flush=True)

if __name__=='__main__':
    brute()
    for name in sys.argv[1:]:
        data=np.array([solve(setup(name,c)) for c in COMB])
        np.save(CACHE/(name+'_finite.npy'),data)
        d=data.mean(0)
        print(name,'vs frozen',np.round((d-d[-1]).mean(1),4),'pure vs Q5',d[0].round(3),flush=True)
