"""Pay only for information value beyond a precommitted second action."""
from stress42 import *
from transfer42 import adjust,alias
from shadow42 import stack, prices42, reprice

def adjusted(ds,seed=None,sl=True,dst=True,**kw):
    c=stack(ds,seed,sl=sl,dst=dst,**kw)
    f=alias(initial(source(ds)[0]))['swing']/2
    return adjust(c,.005*f,[1],'N')

def option(c,prices,eps=.1,weight=1.,outside=0.):
    # Both depths use the same scarcity prices and outside-option adjustment.
    # The committed route (both purchases regardless of reply) is not information.
    w=reprice(c,prices,method='full',eps=eps)
    s=w.tables
    for a in (1,2):
        j=a-1
        committed=lower(c.first[a]+s.later[a],c.p[a],eps)-prices[j]
        insurance=s.two[:,j]-np.maximum(committed,s.one[:,j])
        assert insurance.min()>-1e-10
        s.two[:,j]=s.one[:,j]+weight*insurance
    opportunity=outside*np.maximum(0,s.one[:,::-1])
    s.one-=opportunity
    s.two-=opportunity
    return w

def probe(ds):
    c=adjusted(ds)
    result={}
    for px in (0.,.5,1.):
        prices=px*prices42(ds,c)
        for out in (0.,.5,1.):
            for wt in (.5,1.):
                w=option(c,prices,weight=wt,outside=out)
                a,o=allocate(ds,w)
                y=score(ds,a)
                result[px,out,wt]=np.stack([(y['plan']-y[k]).sum(0) for k in ['myopic','tight','eight']])
    return result
if __name__=='__main__':
    data=[probe(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,'my',z[:,0].sum(1),'tight',z[:,1].sum(1),'dis8',z[3,2],flush=True)
