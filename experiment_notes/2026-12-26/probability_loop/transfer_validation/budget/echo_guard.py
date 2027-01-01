"""Post-query comparison with an actual, paid verifier point. No label features."""
from echo_local import archive, plans, allocate, prequery, np
from echo_value import norm


def compare(D, obs, start, end):
    # Remap historical column numbers. No distances for sampled names are
    # cached in this archive, so leave name resolutions untouched.
    remap = np.array([0,6,7,8,1,2,3,4,5]+[9]*5)
    s,k = remap[start],remap[end]
    n = len(k)
    j = np.arange(n)
    full = np.full((n,10,10),1e6)
    full[:, :8,:8] = D
    full[:, 8,:8] = full[:, :8,8] = obs
    full[:, 8,8] = 0.
    ds,dk = full[j,s,:8], full[j,k,:8]
    known = (full[j,s,s]==0)&(full[j,k,k]==0)&(obs.min(1)<1e5)
    possible = known & (full[j,s,k]>200) & (full[j,s,k]<1e5)
    # Discount shared errors by including a state-independent repeat likelihood.
    valid = np.diagonal(D,axis1=1,axis2=2)<1e5
    p = valid.astype(float)
    p[:,6:] *= .5
    p = norm(p)
    direct = norm(valid[:,:6].astype(float))
    like = sum(1/(1+(obs/r)**2) for r in (200,750))/2
    echo = (direct*like[:,:6]).sum(1,keepdims=True)
    broad = (dk<=2500)*1. - (ds<=2500)
    local = sum((dk<=r)*1. - (ds<=r) for r in (1,25,200,750,2500))/5
    out = {'always': np.ones(n,bool),
           'count': ~possible | (broad[:,:6].sum(1)>=0)}
    for name,q in [('prior',p),('signal',norm(p*like)),('mixed',norm(p*(like+echo)))]:
        gains = (q*local).sum(1)
        gain25 = (q*broad).sum(1)
        out[name] = ~possible | (gains>=-1e-10)
        out[name+'_guard'] = ~possible | (gain25>=-1e-10)
        out[name+'_joint'] = ~possible | (gain25+gains>=-1e-10)
        fine = (q*((dk<=200)*1.-(ds<=200))).sum(1)
        out[name+'_safe'] = out[name+'_guard'] | (fine>1e-10)
        out[name+'_weak'] = out[name+'_guard'] | (gains>1e-10)
        out[name+'_far'] = out[name+'_safe'] | (full[j,s,k]<=2500)
    return out


def evaluate(b,v,ids):
    i = np.arange(len(v))
    D = prequery(b,v)[ids]
    obs = np.column_stack((b['xc'][ids],b['xg'][ids],b['vx'][ids]))
    obs[np.diagonal(D,axis1=1,axis2=2)>=1e5] = 1e6
    pre = b['idx'][i,2*v][ids]
    post = b['idx'][i,2*v+1][ids]
    return compare(D,obs,pre,post)


def run(ds):
    b,v,pool = archive(ds)
    routes = plans(b,v)
    i = np.arange(len(v))
    delta = b['hit'][i,2*v+1] - b['hit'][i,2*v]
    print(ds)
    for route in ['flat','mixture','spread','coarse_mixture']:
        ids = allocate(pool,routes[route],b['tie'])
        result = evaluate(b,v,ids)
        print(route, ' '.join('%s:%d/%d'%(k,h.sum(),h[-1]) for k,a in result.items()
                               for h in [delta[ids[a]].sum(0)]))
if __name__ == '__main__':
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        run(ds)
