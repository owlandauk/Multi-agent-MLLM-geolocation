from pathlib import Path
import os, json, sys, hashlib
HERE=Path(__file__).resolve().parent
JOB=HERE.parent/'yfcc26k_v4_20261226'
if '--control' in sys.argv:JOB=HERE.parents[1]/'yfcc26k_v4'
sys.path.insert(0,str(JOB))
import score
from engine import Split, B,C,N,G,V,X,Q,T,gate,scale,np,summary
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


PLAN_HASH='c8b055dbd6abab3b6873cdf2b887a42ba1f4c966361be0569cb681abf4a120df'

LOCK='adbda66fda9042a0fb802fcdf70ad3f5bebecd9603e4637cdc167c4e5b1242d1'

def mean_valid(a,valid,axis=-1):
    return (a*valid).sum(axis)/np.maximum(valid.sum(axis),1)

def init(s):
    # No absolute coordinate, ID, ground truth, or geographic priors enter these kernels.
    s.U=sum((s.D<=r).astype(np.float32) for r in T)/5
    s.soft=sum(1/(1+(s.D/r)**2) for r in T)/5
    s.soft*=s.D<1e5
    s.regional=sum(1/(1+(s.D/r)**2) for r in T[2:])/3
    s.regional*=s.D<1e5
    return s

def best(s,score,cols):
    return np.asarray(cols)[np.where(s.ok[:,cols],score[:,cols],-np.inf).argmax(1)]

def mbr(s,cols,kernel,action=None):
    k=getattr(s,kernel)
    return best(s,k[:,:,cols].sum(2),cols if action is None else action)

def medfast(s,cols):
    # Reuse precomputed geographic distances. Match original scalar tie handling.
    ok=s.ok[:,cols]
    scores=(s.D[:,cols][:,:,cols]*ok[:,None,:]).sum(2)
    scores=np.where(ok,scores,np.inf)
    p=np.asarray(cols)[scores.argmin(1)]
    if len(cols)>1:
        for i in np.flatnonzero(((scores<=scores.min(1,keepdims=True)+1e-7)&ok).sum(1)>1):
            js=[k for k in cols if s.ok[i,k]]
            z=[tuple(s.P[i,k]) for k in js]
            p[i]=js[z.index(gate.medoid(z))]
    return p

def ratio(s,a,b,groups,kernel='regional'):
    # Elements in [-1,1] indicate preference for the challenger. Empty = ignorance.
    k=getattr(s,kernel)
    votes=[]
    for cols in groups:
        z=k[s.i,b][:,cols]-k[s.i,a][:,cols]
        valid=s.ok[:,cols].copy()
        if cols==N or cols==[G]:valid&=s.city[:,cols]
        if cols==[V]:valid&=s.city[:,cols]|s.street[:,cols]
        mu=mean_valid(z,valid)
        sd=mean_valid((z-mu[:,None])**2,valid)**.5
        votes.append((mu,sd,valid.mean(1)))
    return votes

def fuse(votes,mode):
    # Simple support for either coordinate or the full set {a,b}.
    # The SL proxy shrinks a signed vote according to within-prompt disagreement.
    z=np.stack([m*coverage*(1 if mode=='mean' else np.maximum(.3,1-sd))
                for m,sd,coverage in votes],axis=1)
    if mode in ('mean','sl'):return z.sum(1)
    plus,minus=np.maximum(z,0),np.maximum(-z,0)
    unknown=1-abs(z)
    # Conjunctive rule for all families, put ALL conflict on the full frame once.
    u=unknown.prod(1)
    p=(plus+unknown).prod(1)-u
    m=(minus+unknown).prod(1)-u
    conflict=np.maximum(0,1-p-m-u)
    assert np.allclose(p+m+u+conflict,1)
    if mode=='yager':return p-m
    if mode=='dempster':return (p-m)/np.maximum(1-conflict,1e-9)
    raise ValueError(mode)

def combine(s,a,b,groups,mode,aux=False,kernel='regional'):
    votes=ratio(s,a,b,groups,kernel)
    if aux:
        # Project the archived 7B country distribution onto a pair of observed labels.
        known=(s.cc[s.i,a]!='')&(s.cc[s.i,b]!='')&(s.cc[s.i,b]!=s.cc[s.i,a])
        post=s.post[s.i,b]-s.post[s.i,a]
        votes.append((post,np.zeros(s.n),known.astype(float)))
    score=fuse(votes,mode)
    return np.where(s.valid(b)&((score>0.05)|~s.valid(a)),b,a)

def groups_for(q,x,extra):
    groups=[C]
    if q:groups.append(q)
    if x:groups.append([X])
    if extra:groups.extend([[G],N,[V]])
    return groups

def global_vote(s,groups,kernel='regional',shrink=True):
    # One family is one source, regardless of how many samples it emitted.
    k=getattr(s,kernel)
    out=np.zeros_like(s.ok,float)
    for cols in groups:
        valid=s.ok[:,cols].copy()
        if cols==[V]:valid&=s.street[:,cols]|s.city[:,cols]
        if cols==[G] or cols==N:valid&=s.city[:,cols]
        z=k[:,:,cols]
        mean=mean_valid(z,valid[:,None,:])
        sd=mean_valid((z-mean[:,:,None])**2,valid[:,None,:])**.5
        reliability=valid.mean(1)[:,None]
        out+=mean*reliability*(1-sd if shrink else 1.)
    return out

def mixed_no32(s):
    """7B and five Qwen3 draws, with no 32B signal or learned routing."""
    votes=global_vote(s,groups_for(Q,False,True),'soft',shrink=False)
    return scale(s,best(s,votes,C+Q),x=False,rule='city',fine=500)

def mixed_full(s):
    """7B + 32B + Q3 five samples. No Q3 T0 and no trained router."""
    groups=groups_for(Q,True,True)
    f=lambda h:scale(s,h,rule='city',fine=500)
    return combine(s,f(medfast(s,C+Q)),f(mbr(s,C+Q,'regional')),groups,'sl')

def evaluate(src,tag):
    for row in src['rows']:
        assert len(row['Q']) in (5,6)
        row['Q']=[p[:2]+[None,None,None] for p in row['Q'][:5]]
    s=init(Split(src,tag))
    s.hasQ=True
    assert s.P.shape==(s.n,19,2)
    result={'n':s.n,'km':T.tolist(),'V3':summary(s,s.base)}
    for fn in (mixed_no32,mixed_full):
        pred=fn(s)
        entry=summary(s,pred)
        entry['strict_five']=min(entry['net'])>0
        points=[tuple(s.P[i,k]) if s.ok[i,k] else None for i,k in enumerate(pred)]
        h=gate.hit_vectors(points,[{'gt':g} for g in s.gt])
        assert np.array_equal(np.array([h[t] for t in T]).T,s.hit(pred))
        result[fn.__name__]=entry
    return result

def main():
    assert __debug__ and digest(JOB/'plan.json')==PLAN_HASH
    plan=json.loads((JOB/'plan.json').read_text())
    assert all(digest(JOB/p)==h for p,h in plan['files'].items())
    if '--control' in sys.argv:
        import gzip
        srcdir=Path(os.environ.get('GEO_ARCHIVE','/private/tmp/geo_research_dec26'))
        with gzip.open(srcdir/'replay.json.gz','rt') as f:src=json.load(f)
        for tag in ('im2gps3k','yfcc4k'):
            ref=json.loads((HERE.parent/(tag+'_audit.json')).read_text())['results']
            data=evaluate(src[tag],tag)
            for k in ('mixed_full','mixed_no32'):
                for field in ('net','acc','fixes','breaks'):assert ref[k][field]==data[k][field]
            print(tag,'locked control passed')
        return
    if '--preflight' in sys.argv:
        print('Frozen CPU evaluator and input plan matched')
        return
    os.chdir(JOB)
    assert Path('run.exit').read_text().strip()=='0'
    scored=json.loads(Path('results.json').read_text())
    assert scored['plan']==PLAN_HASH and scored['protocol']==digest(Path('protocol.json'))
    assert scored['n']==21423
    result=evaluate(score.load_inputs(plan),'yfcc26k')
    assert result['V3']['acc']==scored['V3']['acc']
    result.update(protocol=scored['protocol'],plan=PLAN_HASH,lock=LOCK,evaluator=digest(Path(__file__)))
    for k in ('mixed_no32','mixed_full'):print(k,result[k]['net'],result[k]['macro'],flush=True)
    tmp=HERE/'completed.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(HERE/'mixed.json')

if __name__=='__main__':main()

