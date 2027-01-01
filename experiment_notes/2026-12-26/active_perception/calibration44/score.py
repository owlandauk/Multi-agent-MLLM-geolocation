"""Frozen V43 extension; no labels, references or unpurchased answers in scoring."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from context43 import ARCHIVE,LOCK,sha,zipfile,io
from final43 import np,NS,source,inputs43,retain,decide,geo,RADII,sets
from posterior43 import freq
from functools import lru_cache

def freeze(ds):
    with zipfile.ZipFile(ARCHIVE) as ar:
        with np.load(io.BytesIO(ar.read('predictions/'+ds+'.npz'))) as z:
            assert np.array_equal(source(ds)[0].tie,z['tie'])
            return z['mask'],z['position']

def state(ds,m):
    r=inputs43(ds,m,retain(ds,m,.25))
    assert not r.s.ok[:,8].any()
    assert not (r.s.ok[:,7]&(m<2)).any()
    assert not (r.s.ok[:,9:]&((m%2)==0)[:,None]).any()
    old=decide(r)
    # Country vs coordinate agreement and ambiguity are observable before scoring.
    q=np.concatenate([old[:,None],r.x,r.lex[:,:7],r.alt,r.city],1)
    direct=r.x[:,:6]
    agree=geo(direct,r.lex[:,:6])
    free=np.concatenate([direct,r.lex[:,:6]],1)
    names=np.concatenate([r.x[:,6:7],r.x[:,9:]],1)
    street=np.concatenate([r.x[:,7:8],r.city],1)
    x=np.concatenate([free,names,street],1)
    ok=np.isfinite(x).all(2)
    same=np.isfinite(r.lex[:,:6,0])
    # Split the source's vote among its coordinate and name when they differ.
    wd=np.where(same,.5,1.)*np.where(r.s.text[:,:6],1.,.55)*np.where(r.g.pos[:,:6]<.5,.4,1.)
    wl=np.where(agree<=25,.5,np.where(agree<=750,.7,.45))
    wn=np.where(r.s.spec[:,[6,9,10,11,12,13]],1.,.18)
    wv=np.column_stack([np.where(r.s.spec[:,7],1.,.15),r.w*(.5+.5*r.match)])
    raw=np.column_stack([wd,wl,wn,wv])*ok
    raw[:,12]*=1.5
    # Discount common fallback coordinates from other cohorts, no labels.
    f=freq(ds,x)
    discount=(1+f/.003)**(-.5)
    d=np.nan_to_num(geo(q[:,:,None],x[:,None]),nan=1.e7)
    weights=raw*discount
    fam=[slice(0,12),slice(12,18),slice(18,21)]
    for sl in fam:
        dup=(geo(x[:,sl,None],x[:,None,sl])<=25).sum(2).clip(1)
        weights[:,sl]/=np.sqrt(dup)
    return NS(q=q,old=old,gap=geo(old[:,None],q),valid=np.isfinite(q).all(2),
              d=d,fam=fam,weights=weights,raw=raw,x=x,r=r)

def opinions(s,discount=True):
    # Source families have different achievable spatial precision.
    sub=[]
    weight=s.weights if discount else s.raw
    for j,sl in enumerate(s.fam):
        w=weight[:,sl]
        total=w.sum(1)[:,None,None]
        # Smooth tolerance around radius. City centroids don't imply street accuracy.
        yes=[]
        for k,radius in enumerate(RADII):
            support=1/(1+(s.d[:,:,sl]/radius)**4)
            yes.append((support*w[:,None]).sum(2))
        within=np.stack(yes,2)
        within[:,:,0]*=[.6,.25,.85][j]
        strength=total**.5
        mu=within/total.clip(1.e-10)
        sub.append((mu,strength))
    return sub

def fuse(sub,sl=True,dst=True):
    # Binary near/far frames. Yager sends conflict to ignorance.
    belief=0.;reject=0.;unknown=1.;count=0.;avg=0.
    for mu,n in sub:
        z=n/(n+1.) if sl else (n>0)*1.
        b=mu*z;d=(1-mu)*z;u=1-z
        belief=belief*(1-d)+unknown*b
        reject=reject*(1-b)+unknown*d
        unknown=unknown*u
        avg+=b-d;count+=(n>0)
    conflict=(1-belief-reject-unknown).clip(0,1)
    if dst:
        pro=belief;vac=unknown+conflict
    else:
        pro=.5+.5*avg/count.clip(1);vac=np.zeros_like(pro)
    prob=pro+.5*vac
    return NS(prob=prob,conflict=conflict,ignorance=vac,pro=pro)

def choose(s,y):
    # Compare one coordinate across all five radii. Keep exact ties at V43.
    delta=y.prob-y.prob[:,:1]
    margin=delta.mean(2)
    span=(s.gap>25)
    safe=(delta[:,:,3:]>=-.01).all(2)
    close=(s.gap<=25)&(s.gap>1)
    family=np.stack([((s.d[:,:,sl]<=200)&(s.weights[:,None,sl]>0)).any(2) for sl in s.fam],2).sum(2)
    stronger=family>family[:,:1]
    conf=(y.conflict.mean(2)<=y.conflict[:,:1].mean(2)+.05)
    for k,gate in [('free',s.gap>0),('near',close),('broad',span&safe),('agree',span&safe&stronger),
                   ('careful',span&safe&stronger&conf),('local',span&safe&(s.gap<=750)),('distant',safe&(s.gap>750))]:
        rating=np.where(gate&s.valid,margin,-1)
        j=rating.argmax(1)
        yield k,j,rating[s.r.i,j]
