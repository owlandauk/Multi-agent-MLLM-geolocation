from budget_compare import *
from obs import forecast
from scipy.special import ndtr
def feat(b,j):
    i,D,a=b.i,b.D,b.a
    return (D[i,a][:,C],D[i,a,1],b.city,b.x1 if j else b.x0,
            np.where(j,D[i,a,2],1e6),np.where(j,D[:,1,2],1e6),(b.vn|b.street)&bool(j),
            D[:,1,C],np.where(j,D[:,2,C],1e6))
def setup(b):
    b.feat=[feat(b,j) for j in range(2)]
    b.rank=np.argsort(np.argsort(b.tie))
    b.rule,b.out=build(b,'rule')
    b.stop=b.labels[b.i,b.out[b.i,b.v*2]]
    b.gain=b.labels[b.i,b.out[b.i,b.v*2+1]]-b.stop
    _,b.g=np.unique(b.group,return_inverse=True)
    b.ng=b.g.max()+1
    return b
def score(b,opts):
    if opts=='rule':return b.rule
    if opts=='mixed':return build(b,'mixed')[0]
    return np.column_stack([forecast(*f,**opts) for f in b.feat])
def eval_mask(b,s,p):
    k=s[b.i,b.v.astype(int)]
    x=np.zeros(len(k),bool)
    x[np.lexsort((b.rank,-np.where(b.x,k,-np.inf)))[:round(p*b.x.sum())]]=True
    assert np.all(~x|b.x)
    return x
def test(b,opts,p):
    s=score(b,opts)
    x=eval_mask(b,s,p)
    delta=b.stop+x[:,None]*b.gain-b.ref
    tot=delta.sum(0)
    block=np.zeros((b.ng,5),int)
    np.add.at(block,b.g,delta)
    z=tot/np.maximum(np.linalg.norm(block,axis=0),1.)
    return tot,ndtr(z).prod()
if __name__=='__main__':
    data=[setup(read(ds)) for ds in DS]
    for p in [.4,.5]:
        for opt in ['rule','mixed']+[dict(mode=m) for m in ['channel','change','model','flat','symmetric','alternative','extreme']]:
            vals=[test(b,opt,p) for b in data]
            print(p,opt,*(str(round(100*w))+'% '+str(z.tolist()) for z,w in vals))
