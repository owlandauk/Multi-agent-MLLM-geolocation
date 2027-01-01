"""Resample photographers, keeping V and the archived candidate pool fixed per photo."""
from echo_route import archive, scores, evaluate, allocate, np


def bootstrap(ds, reps=4000):
    b,v,p = archive(ds)
    r = scores(b,v)
    ids = np.flatnonzero(p)
    guards = evaluate(b,v,ids)
    _,g = np.unique(b['group'],return_inverse=True)
    n = len(g)
    ng = int(g.max()+1)
    rng = np.random.default_rng(20261228)
    i = np.arange(n)
    delta = (b['hit'][i,v*2+1]-b['hit'][i,v*2])[ids].astype(int)
    variants = [('regional_rule','always'), ('regional_rule','mixed_guard'),
                ('regional_rule','signal_guard'), ('guarded_mixture','mixed_guard'),
                ('guarded_signal','mixed_guard'), ('hybrid_signal','mixed_guard')]
    orders = {k:np.lexsort((b['tie'][ids],-r[k][ids])) for k,_ in variants}
    values = np.empty((reps+1,len(variants),5))
    for j in range(reps+1):
        m = np.bincount(rng.integers(ng,size=ng),minlength=ng)[g] if j else np.ones(n,int)
        budget = round(.45*m[ids].sum())
        counts = {}
        for k,o in orders.items():
            w = m[ids[o]]
            take = np.zeros(len(ids),int)
            take[o] = np.minimum(w,np.maximum(0,budget-w.cumsum()+w))
            assert take.sum()==budget
            if not j:
                assert np.array_equal(ids[take>0],np.sort(allocate(p,r[k],b['tie'])))
            counts[k] = take
        for t,(k,h) in enumerate(variants):
            values[j,t] = ((counts[k]*guards[h])@delta)*100/m.sum()
    print(ds,len(ids),round(.45*len(ids)),ng,flush=True)
    for a,b0 in [(1,0),(1,2),(3,1),(3,4),(3,0),(5,1)]:
        diff = values[:,a]-values[:,b0]
        u = diff[1:,-1]
        z = diff[1:].mean(1)
        print(a,b0,np.rint(diff[0]*n/100).astype(int),
              'macro/coarse: pp,95%,win',*(np.round([d,*np.percentile(w,[2.5,97.5]),(w>1e-10).mean()],4)
                  for d,w in [(diff[0].mean(),z),(diff[0,-1],u)]),flush=True)


if __name__ == '__main__':
    for dataset in ('yfcc4k','yfcc26k','im2gps3k'):
        bootstrap(dataset)
