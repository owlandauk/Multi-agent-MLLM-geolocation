"""Frozen ablations for the correlated-name correction."""
from locked import *
from decision7 import choose

FOLDER=ROOT/'locked2'
FOLDER.mkdir(exist_ok=True)
def stamp():
    h=hashlib.sha256(digest().encode())
    for module in ('decision7','confirm7'):
        h.update(Path(__file__).with_name(module+'.py').read_bytes())
    return h.hexdigest()
def outcomes(b,s,d):
    return np.stack([choose(view(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool)),s,d)
                     for v,n in product([False,True],repeat=2)])

@lru_cache(maxsize=12)
def history(name,s,d):
    b=load7(name)
    return b.f,b.z,reward(b.D,outcomes(b,s,d),b.spec),b.group
def source(name,b,s,d):
    src=[ds for ds in DEV if ds!=(name if name in DEV[:2] else 'original')]
    f,z,r,g=map(np.concatenate,zip(*(history(ds,s,d) for ds in src)))
    excluded=b.group if name in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
    keep=~np.isin(g,excluded)
    assert not np.intersect1d(g[keep],excluded).size
    return prior(f[keep],z[keep],r[keep],b.f)

def evaluate(name):
    b=load7(name)
    n=len(b.i)
    fixed={};dynamic={}
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        t=outcomes(b,s,d)
        fixed['B'+tag]=(b.q[2*s+d],t)
        fixed['only'+tag]=(b.q[3],t)
        p,u=source(name,b,s,d)
        q,now,baseline,r=policy(b,p,u,s,d,utility='regional')
        dynamic[tag+'1']=(q,r,t)
        dynamic[tag+'0']=(now,r,t)
        if s*d:
            fixed['old']=(b.q[3],b.init)
            fixed['A11']=(b.q[3],bank(b,'oploc'))
            for tag in ['opinion','prior','repeat','coarse','guard']:
                block=np.stack([choose(view(b,np.full(n,v,bool)),without=tag) for v in (False,True)])
                fixed[tag]=(b.q[3],np.repeat(block,2,axis=0))
            dynamic['react']=(baseline,r,t)
            # Pure finite planner and one-step policy have no heuristic V prior.
            qs,vs,_,ns=policy(b,p,u,utility='signed')
            dynamic['pure']=(qs-baseline,ns,t)
            dynamic['pure_now']=(vs-baseline,ns,t)
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest(),model=stamp())
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,r,t) in dynamic.items():pack['q'+k]=q;pack['n'+k]=r;pack['t'+k]=t
    folder=FOLDER/name
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'arms.npz',**pack)
    print(name,flush=True)

if __name__=='__main__':
    print(stamp(),flush=True)
    for name in sys.argv[1:]:evaluate(name)
