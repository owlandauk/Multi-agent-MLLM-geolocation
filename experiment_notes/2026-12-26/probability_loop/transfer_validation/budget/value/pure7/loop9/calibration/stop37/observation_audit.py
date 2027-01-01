"""Cross-cohort predictive checks. Target outcomes are revealed only to the scorer."""
import numpy as np
from candidate_stop37 import (DEV, ref, history, cohort7, initial, context, priors, program,
                              option, compute, evaluation2, event_n, after_v)


def joint_prior(ds, x, strength=24):
    """Predict 7 name outcomes x 8 hierarchy outcomes using paired historical calls."""
    sources = [k for k in DEV if k != (ds if ds in DEV[:2] else 'original')]
    features, v, n, groups = map(np.concatenate, zip(*(history(k) for k in sources)))
    excluded = cohort7(ds).group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep = ~np.isin(groups, excluded)
    assert not np.intersect1d(groups[keep], excluded).size
    features = features[keep]
    labels = n[keep]*8 + v[keep]
    query = context(x)
    prior = np.bincount(labels, minlength=56)/len(labels)
    for col, target in zip(features.T, query.T):
        counts = np.zeros((max(col.max(), target.max())+1, 56))
        np.add.at(counts, (col, labels), 1)
        matched = counts[target]
        prior = (matched + strength*prior)/(matched.sum(1, keepdims=True) + strength)
    joint = prior.reshape(-1, 7, 8)
    pv, pn = priors(ds)
    np.testing.assert_allclose(joint.sum(1), pv)
    np.testing.assert_allclose(joint.sum(2), pn)
    return joint


def scores(p, z):
    p = np.maximum(p, 1.e-10)
    p = p / p.sum(1, keepdims=True)
    truth = p[np.arange(len(z)), z]
    return np.array([-np.log(truth).mean(), (1 - 2*truth + (p*p).sum(1)).mean()])


def audit(ds):
    b, t, _, _, f, pilot, pn = program(ds)
    current, before, after = compute(b, f, pn, pilot)
    control = evaluation2(ds)[3]['myopic']
    boost = .25*np.where(pilot, 0., option(pn, after))
    n = current%2 == 1
    v = current >= 2
    joint = joint_prior(ds, initial(b))
    print(ds, 'active', (boost>1.e-10).sum(), 'max', round(boost.max(), 5),
          'N above price/quota', (f.n0>.5).sum(), b.nlim,
          'N/V changed', (n != (control%2 == 1)).sum(), (v != (control>=2)).sum(),
          'selected indices changed', (t[current,b.i]!=t[control,b.i]).sum(),
          'reactive switches', ((v!=(before>.175))&n&~pilot).sum())
    # No policy consumes these targets. Also check the deployment subset where N
    # was bought, V not yet bought, and the planner must price the V action.
    zn = event_n(b, b.i>=0)
    zv = after_v(b, b.i>=0)
    unconditional = joint.sum(1)
    conditional = joint[b.i,zn]
    for key, mask in [('all',b.i>=0), ('after N',n&~pilot)]:
        base = scores(unconditional[mask],zv[mask])
        revised = scores(conditional[mask],zv[mask])
        print(key, mask.sum(), 'V NLL,Brier', base.round(5), revised.round(5))
    print('N NLL,Brier', scores(pn,zn).round(5), scores(joint[b.i,:,zv],zn).round(5))


if __name__ == '__main__':
    for dataset in ('im2gps3k','yfcc4k','complete','disjoint'):
        audit(dataset)
