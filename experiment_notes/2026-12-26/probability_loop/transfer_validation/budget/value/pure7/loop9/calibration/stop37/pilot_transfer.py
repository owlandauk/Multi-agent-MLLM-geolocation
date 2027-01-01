"""Diagnostic only: transfer adjusted V outcome probabilities to the existing stop policy."""
import numpy as np
from candidate_stop37 import (program, after_v, event_n, values, option, compute,
                              initial, utility, buy, take)
from observation_audit import joint_prior, scores


def normalize(x):
    return x / x.sum(1,keepdims=True).clip(1.e-10)


def test(ds, seeds=12):
    b,t,h,ref,f,_,pn = program(ds)
    x = initial(b)
    joint = joint_prior(ds,x)
    base = joint.sum(1)
    rows = []
    for seed in [None, *range(seeds)]:
        pilot = program(ds,seed)[5]
        m = compute(b,f,pn,pilot)[0]
        v_count, n_count = (m>=2).sum(), (m%2).sum()
        # The same 5% pilot and the same number of queries of each type in every arm.
        z_pilot = after_v(b,pilot)[pilot]
        ratio = (np.bincount(z_pilot,minlength=8)+1)/(base[pilot].sum(0)+1)
        adj = normalize(base*ratio)
        pv = np.where(pilot[:,None],base,adj)
        g = utility(x,pv)
        before,after = values(b,g,pn,pilot)
        priority = g.n0+.25*np.where(pilot,0.,option(pn,after))
        n = buy(b,priority,n_count)
        z = event_n(b,n)
        def select(n, z, before, after):
            q = before.copy()
            q[n] = after[n,z[n]]
            v = pilot|take(q,~pilot,b.tie,v_count-pilot.sum())
            assert v.sum()==v_count and n.sum()==n_count
            return 2*v+n
        adjusted = select(n,z,before,after)
        no_plan = buy(b,g.n0,n_count)
        reactive = select(no_plan,event_n(b,no_plan),before,after)
        # Separate forecast audit on the original policy's non-pilot N purchases.
        observed = (m%2==1)&~pilot
        zn = event_n(b,observed)[observed]
        cond = normalize(joint[b.i[observed],zn])
        alt = normalize((.9*base[observed]+.1*cond)*ratio)
        # Outcome reveal. No labels or unpurchased answers in any of the policies above.
        zv = after_v(b,observed)[observed]
        error = np.stack([scores(a,zv) for a in (base[observed],adj[observed],alt)])
        delta = np.stack([(h[adjusted,b.i]-h[k,b.i]).sum(0) for k in (m,reactive)])
        rows.append((error,delta))
    errors, changes = map(np.stack,zip(*rows))
    print(ds,'default primary V score',errors[0].round(4).tolist(),
          'hits vs current and adjusted myopic',changes[0].tolist())
    print('12 other pilots: mean NLL,Brier',errors[1:].mean(0).round(4).tolist(),
          'pilot better', (errors[1:,1] < errors[1:,0]).sum(0),
          'mean hit deltas',changes[1:].mean(0).round(2).tolist(),flush=True)


if __name__ == '__main__':
    for dataset in ('im2gps3k','yfcc4k','complete','disjoint'):
        test(dataset)
