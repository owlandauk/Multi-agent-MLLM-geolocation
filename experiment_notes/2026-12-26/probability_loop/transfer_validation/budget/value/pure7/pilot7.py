from observe7 import *
def pilot(b):
    # Fixed first batch includes a mix of easy and hard queries, independent of responses.
    seed=np.random.default_rng(20261230)
    ids=seed.permutation(len(b.i))
    mask=np.zeros(len(ids),bool)
    mask[ids[:int(.35*len(ids))]]=True
    return mask

def posterior(b,p,mask):
    h=pre(b)
    z=obs(b)[mask]
    # First correct the domain prior, then refine by observed context.
    hist=np.eye(8)[z]
    ratio=(hist.sum(0)+2)/(p[mask].sum(0)+2)
    post=p*ratio
    post/=post.sum(1,keepdims=True)
    for j in [0,1]:
        count=np.zeros((h[:,j].max()+1,8))
        np.add.at(count,h[mask,j],hist)
        mass=count[h[:,j]]
        post=(mass+32*post)/(mass.sum(1,keepdims=True)+32)
    return post

def utility(b,p,u,mode='ratio',sl=True,dst=True,scale=.2,price=.5):
    q,now,n=policy7(b,p,u,sl,dst,mode,scale,price)
    return q,now,n

def pilot_eval(ds):
    b=cohort7(ds)
    p,u,old=forecast(ds)
    i=b.i;z=obs(b)
    t=outcomes(b,1,1)
    ref=b.hit[i,choose(view(b))]
    out={}
    for share in [0,.15,.35]:
        mask=pilot(b)
        if share!=.35:
            mask[:]=False
            mask[np.random.default_rng(20261230).permutation(len(i))[:int(share*len(i))]]=True
        post=posterior(b,p,mask)
        def cal(prob):
            return [((prob-np.eye(8)[z])**2).sum(1)[~mask].mean(),-np.log(prob[i,z].clip(1.e-10))[~mask].mean()]
        print(ds,share,np.round([cal(v) for v in (p,post)],3))
        for mode in ('ratio','mix','echo','blend'):
            q,now,n=utility(b,post,u,mode)
            for tag,h in [('bell',q),('my',now)]:
                k=simulate(b,t,h+mask*5,n)
                out[str(share)+mode+tag]=(b.hit[i,k]-ref).sum(0)
    return out
if __name__=='__main__':
    data=[pilot_eval(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0] if not k.startswith('0r') and not k.startswith('0m') and not k.startswith('0e') and not k.startswith('0b')})
