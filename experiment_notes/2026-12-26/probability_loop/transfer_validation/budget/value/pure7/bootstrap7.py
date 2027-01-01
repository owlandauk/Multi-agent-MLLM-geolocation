"""Paired photographer bootstrap with V reallocated in each sample.
N quota equals the number of initial gate triggers in that draw, for all arms.
The unlabeled country histogram and external response bank are fixed.
"""
from locked import *

def study(name):
    b=load7(name)
    src=DEST/name/'arms.npz'
    with np.load(src) as z:bank=dict(z)
    assert str(bank['digest'])==digest()
    n=len(b.i)
    ties=np.argsort(np.argsort(b.tie))
    def order(k,t):
        return np.lexsort((t,-k))
    fkeys=bank['fkeys'];dkeys=bank['dkeys']
    keys=[*fkeys,*dkeys,'7','8']
    stage1={};stage2={};first={};second={}
    def compact(y):
        j=np.flatnonzero(y.any(1))
        return j,y[j].astype(int)
    # Share orders across arms where priorities coincide.
    for k in keys[:-2]:
        q=bank['q'+k]
        token=q.tobytes()
        if token not in stage1:stage1[token]=order(q,ties)
        first[k]=stage1[token]
        h=b.hit[b.i,bank['t'+k]]
        if k in fkeys:
            x=b.paid.astype(int)
            stop=h[x,b.i]
            extra=h[2+x,b.i]-stop
            second[k]=(compact(stop-b.med),compact(extra))
        else:
            y=bank['n'+k].T.ravel()
            token=y.tobytes()
            if token not in stage2:stage2[token]=order(y,np.tile(ties,2))
            o=stage2[token]
            j,t=compact((h[1::2]-h[::2]).reshape(-1,5))
            place=np.empty_like(o)
            place[o]=np.arange(len(o))
            second[k]=(compact(h[0]-b.med),compact(h[2]-h[0]),o,j,t,place[j])
    seven=compact(b.seven-b.med)
    def draw(m):
        size=m.sum()
        vc=round(b.vlim*int(size)/n)
        nc=int(m[b.paid].sum())
        def hit(cnt,comp):
            j,t=comp
            return cnt[j]@t
        winners={}
        out=[]
        for k in keys[:-2]:
            o=first[k]
            if id(o) not in winners:
                cnt=m[o];v=np.empty_like(m)
                v[o]=np.minimum(cnt,np.maximum(0,vc-cnt.cumsum()+cnt))
                assert v.sum()==vc
                winners[id(o)]=v
            v=winners[id(o)]
            start,extra,*details=second[k]
            s=hit(m,start)+hit(v,extra)
            if details:
                orderx,j,t,pos=details
                w=np.concatenate([m-v,v])
                end=w[orderx].cumsum()[pos]
                req=w[j]
                paid=np.minimum(req,np.maximum(0,nc-end+req))
                s=s+paid@t
            out.append(s)
        return np.stack([*out,hit(m,seven),np.zeros(5,int)])*100/size
    return keys,draw,bank

def run(name,reps=4000):
    b=load7(name)
    keys,draw,bank=study(name)
    n=len(b.i)
    point=draw(np.ones(n,int))
    for j,k in enumerate(keys[:-2]):
        if k in bank['fkeys']:
            v=take(bank['q'+k],b.i>=0,b.tie,b.vlim)
            r=bank['t'+k][2*v+b.paid,b.i]
        else:
            r=simulate(b,bank['t'+k],bank['q'+k],bank['n'+k])
        assert np.allclose(point[j],(b.hit[b.i,r]-b.med).mean(0)*100),k
    _,g=np.unique(b.group,return_inverse=True)
    ng=int(g.max()+1)
    rng=np.random.default_rng(30001228)
    values=np.empty((reps+1,len(keys),5))
    values[0]=point
    for j in range(1,reps+1):
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        values[j]=draw(m)
    if reps==4000:
        np.savez_compressed(DEST/name/'boot.npz',keys=keys,d=values,digest=digest())
    print(name,ng,reps,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 4000)
