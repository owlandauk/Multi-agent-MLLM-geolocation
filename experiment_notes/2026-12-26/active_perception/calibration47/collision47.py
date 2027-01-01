"""Different place names in the same region vs correlated repeats of a default."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'calibration46'))
from v46 import *
from check import state,context45,relation,choose,geo,geoinfo,freq
from posterior43 import background,unit

def base(ds,m):
    b=source(ds)[0];s=state(ds,m)
    x=context45(ds,s)
    j=choose(s,x,relation(ds,s,x))
    old=s.q[b.i,j]
    return s,x,old

def propose(ds,s,x,old):
    r=s.r
    # One vote per paid reply. Exclude coordinate/name mismatches over 200km.
    ix=[0,1,2,3,4,5,12,13,14,15,16,17,18]
    names=x.words[:,ix]
    z=s.x[:,ix]
    ok=np.isfinite(z[:,:,0])&(names!='')
    ok[:,:6]&=~(geo(z[:,:6],r.lex[:,:6])>200)
    ok[:,6:]&=r.s.spec[:,[6,9,10,11,12,13,7]]
    gap=geo(old[:,None],z)
    pair=geo(z[:,:,None],z[:,None])
    common=(names[:,:,None]==names[:,None,:])|(pair<1)
    valid=ok[:,:,None]&ok[:,None,:]
    diff=valid&~common
    # Independent corroboration from nearby but different named places.
    q=np.concatenate([old[:,None],z],1)
    d=np.concatenate([gap[:,None],pair],1)
    freq0=freq(ds,q)
    near=(d<=25)&ok[:,None,:]
    a=(d<=200)&ok[:,None,:]
    other=(d<=750)&ok[:,None,:]
    distinct=(a[:,:,:,None]&a[:,:,None,:]&diff[:,None]).any((2,3))
    same=common&valid
    w=ok/same.sum(2).clip(1)
    w[:,[6,12]]*=2
    strength=(a*w[:,None]).sum(2)
    tight=(near*w[:,None]).sum(2)
    support=(other*w[:,None]).sum(2)
    # Detect stereotyped coordinates by recurrence at street precision, relative
    # to the number of predictions in the same city in unrelated image sets.
    tree=background(ds)
    u=unit(np.nan_to_num(q))
    unique,idx=np.unique(np.round(u.reshape(-1,3),6),axis=0,return_inverse=True)
    rep=tree.query_ball_point(unique,.1/6371,return_length=True)
    mem=rep[idx.ravel()].reshape(d.shape[:2])/(freq0*(tree.n+7))
    delta=lambda x:x[:,1:]-x[:,:1]
    score=delta(strength+.5*tight+.25*support)
    novel=distinct[:,1:]&~distinct[:,:1]
    agree=(near[:,:,:6].any(2)&near[:,:,6:].any(2))
    peak=(mem[:,:1]>.1)&(mem[:,1:]<mem[:,:1])
    safe=(delta(support)>=0)&(delta(tight)>=0)
    modes={'distinct':novel,'safe':novel&safe,'rare':novel&(delta(freq0)<0),
           'generic':peak&novel,'generic_pair':peak&agree[:,1:]&~agree[:,:1],
           'generic_safe':peak&safe,'generic_lone':peak&(tight[:,:1]<=1)&safe}
    for key,gate in modes.items():
        valid=gate&ok&(gap>25)&(score>0)
        k=np.where(valid,score,0).argmax(1)
        yield key,np.where(valid.any(1)[:,None],z[r.i,k],old)

def examine(ds):
    s,x,old=base(ds,solve(ds,plan(ds)))
    pts=dict(propose(ds,s,x,old))
    h=hits(ds,old)
    for k,q in pts.items():
        d=hits(ds,q)-h
        print(ds,k,'switch',sum(geo(q,old)>0),'net',d.sum(0),'200 fix/break',int(sum(d[:,2]>0)),int(sum(d[:,2]<0)),flush=True)
if __name__=='__main__':
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):examine(ds)
