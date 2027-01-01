"""Hash-based, outcome-blind timing cohort. Sample from disjoint photographers."""
from freeze import verify
from check_regional import *
from pathlib import Path
import hashlib,json
HOME=Path(__file__).resolve().parent
def masks():
    b=data('yfcc26k')
    subset=b['mask_no_dev_or_4k_author']
    t,_,ps,_=regional_plans('yfcc26k',b)
    q,s0,s1,_=ps['main']
    v=take(q,subset,b['tie'],round(subset.sum()*19281/21423))
    x=take(np.where(v,s1,s0),subset&np.where(v,b['eligible'][:,1],b['eligible'][:,0]),b['tie'],round(subset.sum()*12796/21423))
    assert np.array_equal(hits(t,v,x)[subset].sum(0)-t['ref'][subset].sum(0),[10,23,63,93,10])
    return b,subset,v,x
if __name__=='__main__':
    digest=verify()['archive_sha256']
    b,m,v,x=masks()
    order=sorted(np.flatnonzero(m),key=lambda j:hashlib.sha256(('cost-v1/'+str(b['ids'][j])).encode()).digest())
    # Balance the eight possible V / X / V3-X / names path combinations
    # by their observed frequency, including at least one per nonempty stratum.
    strata={}
    for j in order:
        key=''.join(str(int(k[j])) for k in (v,x,b['refx'],b['refn']))
        strata.setdefault(key,[]).append(j)
    counts={k:max(1,round(len(a)*64/len(order))) for k,a in strata.items()}
    while sum(counts.values())!=64:
        sign=1 if sum(counts.values())<64 else -1
        k=max((k for k in strata if counts[k]+sign>=1),key=lambda k:sign*(len(strata[k])*64/len(order)-counts[k]))
        counts[k]+=sign
    weights={j:len(ids)/counts[k]/len(order) for k,ids in strata.items() for j in ids[:counts[k]]}
    sample=[j for j in order if j in weights]
    warm=[j for j in order if j not in weights][:2]
    rows=[dict(weight=weights[j],key=str(b['ids'][j]),V=int(v[j]),X=int(x[j]),X3=int(b['refx'][j]),N=int(b['refn'][j])) for j in sample]
    print('pilot',len(sample),{k:sum(z[k] for z in rows) for k in ('V','X','X3','N')})
    out=dict(sha=digest,rows=rows,warm=[str(b['ids'][j]) for j in warm])
    (HOME/'pilot.json').write_text(json.dumps(out))

