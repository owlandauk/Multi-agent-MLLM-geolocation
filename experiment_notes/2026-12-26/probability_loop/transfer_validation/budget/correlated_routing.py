"""Frozen training-free candidate. First use the six direct draws and G to score
V. Use only purchased V to value X. Resolve all five thresholds with one point.
"""
import numpy as np
from adv_model import geometry, normalize
from cross_final import information
from rel_model import channels


def agreement(D, valid):
    small = normalize(valid * np.array([2, 1, 1, 0, 0, 0, 2 if D.shape[1] == 7 else 1, 1])[:D.shape[1]])
    other = normalize(valid * np.array([0, 0, 0, 1, 1, 1, 0, 0])[:D.shape[1]])
    similarity = sum(1 / (1 + (D/r)**2) for r in (200, 750)) * .5
    home = (similarity * small[:, None, :]).sum(2)
    cross = (similarity * other[:, None, :]).sum(2)
    return small, other, similarity, home, cross


def first_stage(D, anchor, initial):
    assert D.shape[1:] == (7, 7)
    valid = np.diagonal(D, axis1=1, axis2=2) < 1e5
    *_, home, cross = agreement(D, valid)
    i = np.arange(len(anchor))
    # Less priority for remote G when both families exhibit similar local support.
    distant = D[i, anchor, 6] > 750
    duplicate = 1 - abs(home[i, anchor] - cross[i, anchor])
    return initial - .05 * duplicate * distant


def second_stage(D, anchor, city, specific, street, prior):
    assert D.shape[1:] == (8, 8)
    i = np.arange(len(anchor))
    valid, stop, actions = geometry(D, anchor, city, specific, street)
    valid[:, 6] &= city
    valid[:, 7] &= specific
    small, other, K, home, cross = agreement(D, valid)
    mu = normalize(small + other)
    clean = normalize(K * mu[:, None, :])
    repeat = normalize(small * (1 + home - cross))
    # Latent location along axis 1, possible verifier response along axis 2.
    prob = (.5 * (1 + cross - home)).clip(0, 1)[:, :, None]
    mixed = prob * clean + (1 - prob) * repeat[:, None, :]
    # Evaluate a simulated switch relative to stopping. Include the option
    # to decline an unhelpful response, and an extra coarse-scale utility.
    def diff(U):
        return (U[i[:, None], actions] - U[i, stop][:, None, :]).swapaxes(1, 2)
    delta = diff(sum(1 / (1 + (D/r)**2) for r in (1, 25, 200, 750, 2500)) / 5)
    region = diff((D <= 2500) * 1.)
    near = D[i, anchor, :6] <= 200
    both = near[:, :3].any(1) & near[:, 3:].any(1)
    conf = (.5 * ((near.sum(1) >= 4).astype(float) + both))
    baseline = information(D[i, anchor, :6], D[i, anchor, 6], city, D[:, 6, :6], prior, 'pivot')

    def score(obs):
        joint = mu[:, :, None] * obs
        gain = (joint * delta).sum(1)
        opportunity = gain.clip(0).sum(1)
        coarse = (joint * region).sum(1).clip(0).sum(1)
        return baseline + 2 * (opportunity + .5 * coarse + conf * gain.sum(1))

    old = channels(D, anchor, city, specific, street, prior)
    # A specific hierarchy and a local 7B proposal retain the prior controller.
    backed = specific & near[:, :3].any(1)
    def choose(value):
        return np.where(backed, old['consensus'], value)
    return dict(plan=choose(score(mixed)), clean=choose(score(clean)),
                repeat=choose(score(repeat[:, None, :])),
                **{k:old[k] for k in ('consensus','gain_inactive','neutral','agreement','moves')})


def regional(D, k, city, specific):
    """Coverage can break a tie only with cross-family and auxiliary support."""
    i = np.arange(len(k))
    valid = D.diagonal(axis1=1,axis2=2) < 1e5
    ds = D[i,k]
    ok = valid.copy()
    ok[:,9:] = False
    ok[:,6] &= city
    ok[:,7] &= specific
    ok &= (ds>200) & (ds<1e5)
    agree = D<=2500
    ok &= agree[:,:,:3].any(2) & agree[:,:,3:6].any(2)

    def votes(r):
        m = D<=r
        aux = m[:,:,6]*city[:,None]*1. + m[:,:,7]*specific[:,None] + m[:,:,8] + m[:,:,9:].mean(2)
        return m[:,:,:6].sum(2)+.5*aux, aux
    coarse,g = votes(2500)
    fine,h = votes(200)
    mid,u = votes(750)
    aux = g+h+u
    val = coarse+.1*(fine+mid)
    ok &= (aux>=aux[i,k,None]) & (val>val[i,k,None]+1) & (coarse>coarse[i,k,None])
    a = np.where(ok,val,-1e5).argmax(1)
    return np.where(ok[i,a],a,k)


def guard(D, stop, proposed, city, specific):
    x = D[:,8]
    d = D[np.arange(len(stop)),stop,8]
    repeated = (x[:,:6] <= 25).any(1)
    geocoded = ((x[:,6] <= 25) & city) | ((x[:,7] <= 25) & specific)
    return np.where((d > 2500) & repeated & ~geocoded,stop,proposed)
