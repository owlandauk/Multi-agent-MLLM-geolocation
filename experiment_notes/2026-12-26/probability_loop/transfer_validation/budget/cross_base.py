from bench import DS,Path,SimpleNamespace,np
import itertools,json
DIR=Path('/private/tmp/geo_pomdp_budget')
COMB=[''.join(z) for z in itertools.combinations('12345',3)]
def load(ds,choice='345'):
    with np.load(DIR/(ds+'_cross'+choice+'.npz')) as z:b=SimpleNamespace(**z)
    b.start=6-len(choice);b.i=np.arange(len(b.tie))
    b.tieid=np.argsort(np.argsort(b.tie))
    b.v=pick(b,b.q,np.ones(len(b.i),bool),b.vquota)
    b.allow=b.eligible[b.i,b.v.astype(int)]
    b.pool=pick(b,b.prior,b.allow,b.xquota)
    b.limit=round(int(b.xquota)*.45)
    b.x=pick(b,b.sensor,b.pool,b.limit)
    b.orig=b.idx[2*b.v+b.x,b.i]
    b.old=b.hit[b.i,b.orig]
    return b
def pick(b,s,eligible,k):
    if s.ndim==2:s=s[b.i,b.v.astype(int)]
    m=np.zeros(len(b.tie),bool)
    m[np.lexsort((b.tieid,-np.where(eligible,s,-np.inf)))[:k]]=True
    assert np.all(~m|eligible)
    return m
def diag(b):
    i,D,a,q,k=b.i,b.D,b.a,b.qa,b.orig
    print('old vs q5',(b.old-b.med).sum(0),'q vs orig',(b.hit[i,q]-b.old).sum(0),'a vs orig',(b.hit[i,a]-b.old).sum(0))
    dv=b.h[b.v*2+1,i]-b.h[b.v*2,i]
    for tag,m in [('all',i>=0),('x',b.x),('short',b.pool),('off',~b.pool),('conflict',D[i,k,q]>2500),('street',b.v&b.street&(D[i,k,7]<1e-5)),('g',D[i,k,6]<1e-5),('m',D[i,k][:,9:].min(1)<1e-5),('strong',(D[i,q][:,b.start:6]<=750).sum(1)>=2),('weak',(D[i,q][:,b.start:6]<=750).sum(1)<=1)]:
        dx=dv[m&b.pool]
        print(tag,m.sum(),'Q-K',(b.hit[i,q]-b.old)[m].sum(0),'X-stop',dx.sum(0), '2500 flips',abs(dx[:,-1]).sum())
if __name__=='__main__':
    for ds in [DS[1],DS[0],DS[2]]:
        if (DIR/(ds+'_cross345.npz')).exists():print(ds);diag(load(ds))
