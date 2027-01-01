"""Pure-7B locked comparison. All model responses are counterfactual until bought."""
from plan7 import *
from itertools import product
from pathlib import Path
import hashlib

DEST=ROOT/'locked1'
DEST.mkdir(exist_ok=True)
def digest():
    sha=hashlib.sha256()
    for name in ['locked','archive','trials','spatial','extras','evidence7','experiment','response','plan7']:
        sha.update(Path(__file__).with_name(name+'.py').read_bytes())
    return sha.hexdigest()

def compile_study(name):
    b=load7(name)
    i=b.i
    fixed={};dynamic={}
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        q0=b.q[2*s+d]
        t=bank(b,'oploc',s,d)
        fixed['A'+tag]=(q0,t)
        # Compare buying five names before vs after the hierarchical query.
        # The two-stage ablation varies only the continuation term.
        p,u=cross(name,b,'oploc',s,d)
        for utility in (['regional','signed','move','far'] if s*d else ['regional']):
            q,now,baseline,n=policy(b,p,u,s,d,utility=utility)
            dynamic[utility+tag+'1']=(q,n,t)
            dynamic[utility+tag+'0']=(now,n,t)
            if s*d and utility=='regional':
                dynamic['react']=(baseline,n,t)
                dynamic['distance']=(baseline,np.repeat(b.D[i,b.a,6,None],2,axis=1),t)
                dynamic['finite']=(q-baseline,n,t)
                dynamic['finite_now']=(now-baseline,n,t)
        if s*d:
            fixed['geo']=(q0,bank(b,'geoloc'))
            fixed['region']=(q0,bank(b,'op'))
            fixed['old']=(q0,b.init)
        # Keep calls exactly locked for the fusion-only ablation.
        fixed['only'+tag]=(b.q[3],t)
    return fixed,dynamic

def export(name):
    b=load7(name)
    fixed,dynamic=compile_study(name)
    pts={}
    for k,(q,t) in fixed.items():
        v=take(q,b.i>=0,b.tie,b.vlim)
        pts[k]=t[2*v+b.paid,b.i]
    for k,(q,n,t) in dynamic.items():
        pts[k]=simulate(b,t,q,n)
    for (k,t) in pts.items():
        assert not (t==8).any() and np.all(t>=0)
    assert np.array_equal(b.old,pts['old'])
    dest=DEST/name
    dest.mkdir(exist_ok=True)
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest())
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,n,t) in dynamic.items():pack['q'+k]=q;pack['n'+k]=n;pack['t'+k]=t
    np.savez_compressed(dest/'arms.npz',**pack)
    print(name,len(pts),flush=True)

if __name__=='__main__':
    print(digest(),flush=True)
    for name in sys.argv[1:]:export(name)
