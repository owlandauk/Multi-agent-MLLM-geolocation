"""Require regional support from a paid reply for a cross-region reversal."""
from collision47 import *
from final43 import coordinates
from outcome46 import outcome, digest
from cohort46 import shared_rates,static
from cache43 import RADII
import hashlib,os

@lru_cache(None)
def starting_point(ds):
    return coordinates(ds,np.zeros(len(source(ds)[0].i),int))

def accept(s,old,stop):
    # G is free. N occupies 13:18 and V occupies 18:21 in the evidence bank.
    assert s.fam[1]==slice(12,18) and s.fam[2]==slice(18,21)
    new_evidence=s.x[:,13:]
    support=((geo(old[:,None],new_evidence)<=750)&(s.weights[:,13:]>0)).any(1)
    revert=(s.r.m>0)&(geo(stop,old)>750)&~support
    return np.where(revert[:,None],stop,old),revert

def paid_decode(ds,m):
    s,x,old=base(ds,m)
    return accept(s,old,starting_point(ds))[0]

def evaluation(ds):
    # Counterfactuals are isolated in this scorer. No planner receives the table.
    h=hashlib.sha256(digest().encode())
    for name in ['collision47.py','supported47.py']:
        h.update(Path(__file__).with_name(name).read_bytes())
    folder=Path(__file__).parent/'evaluation_cache'
    folder.mkdir(exist_ok=True)
    file=folder/(ds+'_'+h.hexdigest()[:12]+'.npz')
    b=source(ds)[0];t=outcome(ds)
    if not file.exists():
        stop=starting_point(ds)
        vals=[t['11'][0]];changed=[np.zeros(len(b.i),bool)]
        for a in range(1,4):
            s,x,old=base(ds,np.full(len(b.i),a))
            np.testing.assert_array_equal(hits(ds,old),t['11'][a])
            pred,rev=accept(s,old,stop)
            vals.append(hits(ds,pred));changed.append(rev)
            del s,x
        tmp=file.with_suffix(f'.{os.getpid()}.npz')
        np.savez_compressed(tmp,hit=np.stack(vals),changed=np.stack(changed),tie=b.tie)
        tmp.replace(file)
    with np.load(file) as z:
        np.testing.assert_array_equal(z['tie'],b.tie)
        new,changed=z['hit'],z['changed']
    expanded=np.maximum(t['oracle'],hits(ds,starting_point(ds))[None])
    assert (new<=expanded).all()
    return new,changed,expanded

if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):
        y,change,oracle=evaluation(ds)
        b=source(ds)[0];t=outcome(ds);m=solve(ds,plan(ds))
        basehit=t['11'][m,b.i]
        d=y[m,b.i]-basehit
        print(ds,'swaps',change[m,b.i].sum(),'net',d.sum(0),'oracle grows by',
              (oracle[m,b.i]-t['oracle'][m,b.i]).sum(0),'old gap',(t['oracle'][m,b.i]-basehit).sum(0),flush=True)
