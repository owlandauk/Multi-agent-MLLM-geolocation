"""Auxiliary six-7B replay only. Fixed historical V and X candidate pool."""
import csv
import gzip
from pathlib import Path
import numpy as np
from echo_value import value
from stopping import priority

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'observation_control'


def archive(ds):
    with np.load(ROOT/'evidential_control'/(ds+'_cache.npz')) as z:
        b = dict(z)
    with np.load(DATA/(ds+'_extra.npz')) as z:
        b.update(z)
    with gzip.open(DATA/(ds+'_calls.csv.gz'), 'rt') as f:
        rows = list(csv.DictReader(f))
    assert np.array_equal(b['ids'], [r['id'] for r in rows])
    v, pool = [np.array([int(r[k]) for r in rows], bool) for k in ('V','X')]
    i = np.arange(len(v))
    assert np.all(~pool | b['eligible'][i, v.astype(int)])
    assert np.array_equal(b['hit'][i, 2*v+pool], np.array([list(r['selected']) for r in rows], int))
    return b, v, pool


def prequery(b, v):
    n = len(v)
    D = np.full((n, 8, 8), 1e6)
    D[:, :6, :6] = b['cc_dist']
    D[:, 6, 6] = D[:, 7, 7] = 0
    D[:, 6, :6] = D[:, :6, 6] = b['gc']
    D[:, 7, :6] = D[:, :6, 7] = b['vc']
    D[:, 6, 7] = D[:, 7, 6] = b['vg']
    for j, mask in [(6,b['g_city'] & b['g_valid']), (7,v & (b['v_city']|b['v_street']) & (b['av']<1e5))]:
        D[~mask,j,:] = D[~mask,:,j] = 1e6
    return D


def plans(b, v):
    D = prequery(b, v)
    z = value(D)
    d, g, c = b['dist'], b['geo'], b['city']
    rule = priority(d, g, c, np.zeros(len(v)), 'rule')
    flat = c.astype(float)*.5 + .5
    flat *= (g>200)*1. + .5*(g>750) + .5*(g>2500) + ((d.max(1)<=25)&c&(g<=25))
    out = {'rule':rule, 'flat':flat, 'spread':np.minimum(d,20040).mean(1)}
    for k in ('signal','mixture'):
        out[k] = z[k]
        out['flat_'+k] = flat + z[k]
        out['coarse_'+k] = flat + z[k] + z[k+'_coarse']
    return out


def allocate(pool, score, ties):
    ids = np.flatnonzero(pool)
    order = np.lexsort((ties[ids], -score[ids]))
    return ids[order[:round(.45*len(ids))]]


def test(ds):
    b,v,pool = archive(ds)
    routes = plans(b,v)
    i = np.arange(len(v))
    stop = b['hit'][i,2*v]
    delta = b['hit'][i,2*v+1]-stop
    print(ds,len(v),pool.sum(),round(pool.sum()*.45))
    for k, s in routes.items():
        ids = allocate(pool,s,b['tie'])
        d = delta[ids].sum(0)
        print(k,d,d.sum())
    return b,v,pool,routes


if __name__ == '__main__':
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        test(ds)
