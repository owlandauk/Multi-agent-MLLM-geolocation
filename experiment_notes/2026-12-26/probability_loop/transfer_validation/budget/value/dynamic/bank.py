import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dv_replay import *
from dv_decision import priority
from tree import context,symbol,archive_events,calibrate,bellman
from correlated_routing import regional,guard
from rel_post import revised
from types import SimpleNamespace
import functools

DIR=ref.ROOT/'dynamic_v1'
DIR.mkdir(exist_ok=True,parents=True)


def points(b):
    # Precompute all four counterfactual terminal choices. The selection API
    # only receives observations on its path. Hidden points are masked here.
    # The original index cache uses the first occurrence of identical coordinates.
    # If it points at a skipped response, re-index it to an already paid name.
    for j in range(4):
        for u,paid in ((7,j//2),(8,j%2)):
            if paid:continue
            bad=np.flatnonzero(b.idx[j]==u)
            if not len(bad):continue
            names=b.D[bad,u,9:]
            assert (names.min(1)==0).all()
            b.idx[j,bad]=names.argmin(1)+9
    t=revised(b)
    for v in (0,1):
        for x in (0,1):
            D=b.D.copy()
            if not v:D[:,7,:]=D[:,:,7]=1.e6
            if not x:D[:,8,:]=D[:,:,8]=1.e6
            j=2*v+x
            sp=b.specific&bool(v)
            t[j]=regional(D,t[j],b.city,sp)
            if x:t[j]=guard(D,t[j-1],t[j],b.city,sp)
    assert not (t[:2]==7).any() and not (t[::2]==8).any()
    return t


def inputs(b):
    features=context(b.D[:,:7,:7],b.a,b.city)
    z=symbol(b.eligible[:,1],b.specific,b.D[b.i,b.a,7],b.D[:,6,7])
    return features,z


@functools.lru_cache(maxsize=36)
def history(name,c):
    b=ref.cohort(name,c)
    # Explicitly drop scoring arrays before extracting anonymous events.
    for key in ('ref','hit','med','h','labels','old','direct','qa'):
        if hasattr(b,key):delattr(b,key)
    features,z=inputs(b)
    return features,z,archive_events(b.D,points(b),b.specific,b.city),b.group


def archive(name,c):
    sources=[s for s in DS if s!=(name if name in DS[:2] else 'original')]
    return [np.concatenate(t) for t in zip(*(history(s,c) for s in sources))]


def make(name,c):
    b=ref.cohort(name,c)
    t=points(b)
    b.out=b.hit[b.i,t]
    assert np.array_equal(b.out,ref.outcomes(b)[0])
    f,z=inputs(b)
    reference,code,event,groups=archive(name,c)
    # Hold the same reference population for every YFCC26k subset.
    excluded=b.group if name in DS[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(groups,excluded)
    assert not np.intersect1d(groups[keep],excluded).size
    p,stats=calibrate(reference[keep],code[keep],event[keep,:39],f)
    b.vscore=first_stage(b.D[:,:7,:7],b.a,b.q)
    ranks=[]
    for j in (0,1):
        args=feat(b,np.full(len(b.i),j,bool))
        r=second_stage(*args)
        ranks.append(np.stack([priority(*args[:5],r['plan']),r['plan'],r['neutral'],r['consensus'],r['agreement']],1))
    # Scores on the two paths remain separate until the V assignment.
    output=DIR/name
    output.mkdir(exist_ok=True)
    data={k:getattr(b,k) for k in ('tieid','tie','group','vquota','xquota','limit','eligible','prior','out','med','vscore')}
    np.savez(output/(c+'.npz'),**data,z=z,p=p,stats=stats,ref_count=keep.sum(),
             basep=np.bincount(code[keep],minlength=6)/keep.sum(),avg=event[keep].mean(0),actual=archive_events(b.D,t,b.specific,b.city),
             ranks=np.stack(ranks,1),ctx=f,sites=t,dist=b.D[b.i,b.a,6])

def read(name,c):
    with np.load(DIR/name/(c+'.npz')) as file:b=SimpleNamespace(**file)
    b.i=np.arange(len(b.tie))
    b.limit=int(b.limit)
    return b


if __name__=='__main__':
    for name in sys.argv[1:]:
        for c in COMB:
            make(name,c)
            print(name,c,flush=True)
