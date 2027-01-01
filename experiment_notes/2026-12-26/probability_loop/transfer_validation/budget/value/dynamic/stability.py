"""Reallocate paid pilot, V and X for every paired photographer resample."""
from focus import *
from types import SimpleNamespace
import hashlib

SEED=30001228
NAMES=('bellman','one_step','matched_neutral','matched_dv','prior',
       'dv','no_new_x','all_new','neutral','consensus','agreement','correlated')
RESULT=DIR/'paired'
FILES=['stability.py','experiment.py','focus.py','tree.py','bank.py']
def signature():
    return hashlib.sha256(b''.join(Path(__file__).with_name(k).read_bytes() for k in FILES)).hexdigest()

def compile_plan(b):
    n=len(b.i)
    pl=upfront(b)
    # Compress equivalent observation histories, keeping prior eligibility explicit.
    _,idx,f=np.unique(b.ctx[:,-1]*2+b.eligible[:,0],return_index=True,return_inverse=True)
    s=SimpleNamespace(p=b.p[idx],stats=b.stats[idx],eligible=b.eligible[idx],
                      i=np.arange(len(idx)),z=np.zeros(len(idx),int))
    assert np.array_equal(s.p[f],b.p)
    assert np.array_equal(s.stats[f],b.stats)
    h=np.flatnonzero(pl)
    rev=np.argsort(b.tieid)
    def order(q):
        return rev[np.argsort(-q[rev],kind='stable')]
    def xorder(x):
        return np.lexsort((np.tile(b.tieid,2),-x.T.ravel()))
    paths=b.eligible.T.ravel()
    po=xorder(b.prior)
    stop=(b.out[::2]-b.med).reshape(2*n,5)
    delta=(b.out[1::2]-b.out[::2]).reshape(2*n,5)
    ib=np.flatnonzero(stop.any(1))
    ix=np.flatnonzero(delta.any(1))
    stop=stop[ib].astype(int)
    delta=delta[ix].astype(int)
    symbol=b.actual[:,39:41].astype(int)
    assert np.array_equal(symbol!=0,b.actual[:,[5,11]]==1)
    sym=symbol.T.ravel()[ix]
    z=b.z
    def static(x):
        o=xorder(x)
        return o,np.argsort(o)[ix]
    dv=static(b.ranks[:,:,0])
    neutral=static(b.ranks[:,:,2])
    def plan(p,post=True):
        skip,see,keep0,keep1=option(s,p,post)
        q,now=bellman(p,skip,s.stats[:,:,16],see,.01)
        # Within each observation symbol the X order is constant apart from ties.
        key=np.r_[skip,see.ravel()]
        j=np.r_[f,len(idx)+6*f+z]
        o=np.r_[rev,rev+n]
        key=key[j]
        seq=o[np.argsort(-key[o],kind='stable')]
        rank=np.empty_like(seq);rank[seq]=np.arange(2*n)
        rank=rank[ix]
        kk=ix%n
        allow=np.where(ix<n,keep0[f[kk],sym],keep1[f[kk],z[kk],sym])
        return (order(q[f]+100*pl),order(now[f]+100*pl),(seq,rank),allow)
    prior=plan(s.p)
    vo=order(b.vscore)
    def draw(m):
        size=m.sum()
        vcount=round(int(b.vquota)*int(size)/n)
        cap=round(int(b.xquota)*int(size)/n)
        target=round(b.limit*int(size)/n)
        assert m[h].sum()<=vcount
        # The only target observation used to make V decisions is the paid pilot.
        obs=np.bincount(z[h],weights=m[h],minlength=6)
        exp=np.bincount(f[h],weights=m[h],minlength=len(idx))@s.p
        p=s.p*((obs+1)/(exp+1))
        p/=p.sum(1,keepdims=True)
        a,b1,x,keep=plan(p)
        free=plan(p,False)
        def assign(o):
            v=take(m,o,vcount)
            weights=np.concatenate([m-v,v])
            start=weights[ib]@stop
            pool=take(weights*paths,po,cap)
            assert pool.sum()>=target
            def route(policy,accept=True):
                seq,rank=policy
                got=pool[ix]
                end=pool[seq].cumsum()[rank]
                used=np.minimum(got,np.maximum(0,target+got-end))
                return start+(used*accept)@delta
            return route
        v=assign(a)
        old=assign(vo)
        # For matched controls even the post-X acceptance rule is identical.
        return np.array([v(x,keep),assign(b1)(x,keep),v(neutral,keep),v(dv,keep),
                         assign(prior[0])(prior[2],prior[3]),old(dv),old(dv,sym==0),assign(free[0])(free[2])])*100/size
    return draw

def point(b):
    pl=upfront(b)
    p=calibrate_v(b,pl,grouped=False)
    r=model(b,p,post=True)
    pr=model(b,b.p,post=True)
    free=model(b,p)
    closed=model(b,b.p,closed=True)
    def run(q,x,m):
        return evaluate(b,q+pl*100,x,m)
    return 100*np.array([run(r.q,r.x,r),run(r.myopic,r.x,r),run(r.q,b.ranks[:,:,2],r),
            run(r.q,b.ranks[:,:,0],r),run(pr.q,pr.x,pr),
            evaluate(b,b.vscore,b.ranks[:,:,0]),evaluate(b,b.vscore,b.ranks[:,:,0],closed),run(free.q,free.x,free)])/len(b.i)

def boot(name,c,reps=4000):
    b=read(name,c)
    draw=compile_plan(b)
    n=len(b.i)
    _,g=np.unique(b.group,return_inverse=True);ng=g.max()+1
    rng=np.random.default_rng(SEED)
    values=np.empty((reps+1,8,5))
    values[0]=draw(np.ones(n,int))
    assert np.allclose(values[0],point(b)),(values[0],point(b))
    for j in range(1,reps+1):
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        values[j]=draw(m)
    with np.load(CACHE/name/(c+'.npz')) as file:
        assert np.array_equal(b.group,file['group']) and np.array_equal(b.tie,file['tie'])
        old=file['d'][:reps+1]
        assert np.allclose(old[:,0],values[:,5])
    # Prior arrays are from the same seed, group ordering and quotas.
    return np.concatenate([values,old[:,[2,3,4,1]]],axis=1)

def run(name,combos):
    dest=RESULT/name;dest.mkdir(parents=True,exist_ok=True)
    for c in combos:
        d=boot(name,c)
        np.savez_compressed(dest/(c+'.npz'),d=d,version=signature())
        print(name,c,flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2:] or COMB)
