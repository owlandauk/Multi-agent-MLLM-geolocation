"""Matched X allocation on the fixed six-7B pool. Re-rank resampled groups."""
from echo_local import prequery
from echo_guard import archive, plans, allocate, evaluate, np


def scores(b,v):
    r = plans(b,v)
    d,g = b['dist'], b['geo']
    valid = d < 1e5
    support = ((d<=2500).sum(1)+1)/(valid.sum(1)+2)
    spread = (np.where(valid,d,0).sum(1)/valid.sum(1).clip(1)/20040)
    far = (g>1500)
    tight = (d.max(1)<=25)&(g<=25)&b['city']
    for kind in ['signal','mixture']:
        # A local scene needs within-city discrimination, not a second country vote.
        gain = (r['coarse_'+kind] - r['flat_'+kind])
        r['regional_'+kind] = np.where(far,r[kind]+gain,r['flat'])+tight*1.
        r['hybrid_'+kind] = np.where(far, r['flat']*(1-support)+gain+r[kind], r['flat'])+tight*1.
        r['guarded_'+kind] = r['flat']*np.where(far,1-support,1)+r[kind]+gain+tight*1.
    r['hybrid_rule'] = np.where(far,r['flat']*(1-support)+spread,r['flat'])+tight*1.
    r['regional_rule'] = np.where(far,spread,r['flat'])+tight*1.
    for kind in ['signal','mixture']:
        value = r['coarse_'+kind] - r['flat']
        r['add_'+kind] = r['regional_rule'] + value
        r['remote_'+kind] = r['regional_rule'] + value*far
    D = prequery(b,v)
    alt = (d>2500) & valid
    # Extra value only for distant hypotheses backed by another observation type.
    joint = alt & (D[:,:6,6:].min(2)<=200)
    for k in ['signal','mixture']:
        gain = r['coarse_'+k]-r['flat']
        r['backed_'+k] = r['regional_rule']+gain*joint.any(1)
    r['backed_rule'] = r['regional_rule'] + joint.any(1)*1.
    return r


def screen(ds):
    b,v,p = archive(ds)
    r = scores(b,v)
    i = np.arange(len(v))
    d = b['hit'][i,v*2+1]-b['hit'][i,v*2]
    print(ds)
    for k,s in r.items():
        j = allocate(p,s,b['tie'])
        h = d[j].sum(0)
        print(k,h,h.sum())


if __name__ == '__main__':
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        screen(ds)
