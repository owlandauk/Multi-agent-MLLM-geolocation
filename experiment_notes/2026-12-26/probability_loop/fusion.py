"""Two-action evidence model. Decisions depend only on already available records."""
from evidence import *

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

def second(s):
    out={}
    for q in ([[],Q] if s.hasQ else [[]]):
        cols=C+q
        a=medfast(s,cols)
        tag='mix' if q else 'same'
        for x in [False,True]:
            track=tag+('_X' if x else '_7')
            def gate_at(h):
                return scale(s,h,x=x,rule='city',fine=500)
            p=gate_at(a)
            out[track+'_base']=p
            g=groups_for(q,x,True)
            for k in ('regional','soft'):
                for discount in [False,True]:
                    weight=global_vote(s,g,k,discount)
                    ids=cols+([X] if x else [])
                    j=best(s,weight,ids)
                    out[track+'_global_'+k+'_'+str(int(discount))]=gate_at(j)
                b=mbr(s,cols,k)
                alt=gate_at(b)
                for mode in ('mean','sl','yager','dempster'):
                    for aux in ([False,True] if mode=='yager' else [False]):
                        key=track+'_'+k+'_'+mode+('_country' if aux else '')
                        h=combine(s,a,b,g,mode,aux,k)
                        out[key]=gate_at(h)
                        out[key+'_post']=combine(s,p,alt,g,mode,aux,k)
    return out

if __name__=='__main__':
    s=init(Reader().split(DEV))
    assert np.array_equal(medfast(s,C),s.A)
    assert np.array_equal(medfast(s,C+Q),s.med(C+Q))
    r=recap(s,second(s))
    dump('round2_dev.json',r)
    for key in ('same_7','same_X','mix_7','mix_X'):
        pick=[k for k in r if k.startswith(key)]
        show({k:r[k] for k in sorted(pick,key=lambda k:(min(r[k]['net']),r[k]['macro']),reverse=True)[:4]})

