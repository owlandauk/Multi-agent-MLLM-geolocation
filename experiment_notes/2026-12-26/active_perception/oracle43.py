"""Evaluation-only ceilings. Emit aggregates, never an oracle route or labels."""
from context43 import ARCHIVE, LOCK, sha, zipfile, io, source, coordinates, load, np, sets
from cache43 import geo, RADII
from memory43 import COST
from v37_data import points37, lookup15, access37, visible

def budget_ceiling(ok,cost,cap):
    # For one radius each solved image has value 1. Its cheapest successful
    # route dominates every other choice, so sorting gives the exact maximum.
    price=np.where(ok,cost[None,:,None],np.inf).min(axis=1)
    return (np.cumsum(np.sort(price,axis=0),axis=0)<=cap+1.e-7).sum(0)

def assess(ds,z):
    b=source(ds)[0]
    with np.load(io.BytesIO(z.read('predictions/'+ds+'.npz'))) as f:
        assert np.array_equal(f['tie'],b.tie)
        m=f['mask']; old=f['position']; ref=f['hit']
    branches=np.stack([coordinates(ds,np.full(len(m),k)) for k in range(4)],1)
    np.testing.assert_allclose(branches[b.i,m],old,atol=1.e-8)
    gt=load(ds)[0].gt
    def hits(x):
        return geo(x,gt[:,None])[:,:,None]<=RADII
    h=hits(branches)
    np.testing.assert_array_equal(h[b.i,m],ref)
    # Seven initial coordinates, V (index 7), N (indices 9:14).
    # Never include index 8, the excluded expert.
    raw=hits(b.P)
    pool=h.copy()
    pool[:,0]|=raw[:,:7].any(1)
    pool[:,1]|=raw[:,9:14].any(1)
    pool[:,2]|=raw[:,7]
    off=np.zeros(len(m),bool)
    lex=access37(ds,b,visible(b,off,off)).places
    derived=points37(b,lookup15(ds,b),lex)[:,14:]
    expanded=pool.copy()
    expanded[:,0]|=hits(derived).any(1)
    cap=COST[m].sum()
    available=(np.arange(4)[None,:]&m[:,None])==np.arange(4)
    output={'v43':ref.sum(0),
            'four_terminals_same_time':budget_ceiling(h,COST,cap),
            'four_terminals_all':h.any(1).sum(0),
            'paid_reselect':(pool&available[:,:,None]).any(1).sum(0),
            'pool_same_time':budget_ceiling(pool,COST,cap),
            'pool_all':pool.any(1).sum(0),
            'paid_with_lookups':(expanded&available[:,:,None]).any(1).sum(0),
            'all_with_lookups':expanded.any(1).sum(0)}
    assert (output['v43']<=output['four_terminals_same_time']).all()
    assert (output['paid_reselect']<=output['pool_same_time']).all()
    print(ds,len(m),flush=True)
    for k,row in output.items():print(k,(row*100./len(m)).round(2),flush=True)
if __name__=='__main__':
    assert sha(ARCHIVE.read_bytes())==LOCK
    with zipfile.ZipFile(ARCHIVE) as z:
        for ds in sets:assess(ds,z)
