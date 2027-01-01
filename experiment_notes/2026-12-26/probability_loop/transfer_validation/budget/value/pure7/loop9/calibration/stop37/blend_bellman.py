"""Combine empirical transfer with an explicit one-radius correction prior."""
from hybrid_world import hybrid_world
from route_bellman import *
from candidate_stop37 import values
from types import SimpleNamespace as NS

def augment(law,f,before,after,ids,alpha,scale,echo):
    # Prior utility in units of one additional scale hit, with lost opportunities
    # when both queries return the same information. Base cancels in every backup.
    table=law.copy()
    p=law[:,:,:,0]
    table[:,:,:,1:]*=1-alpha
    delta=.2*alpha*p
    table[:,:,:,1:]+=2*delta[...,None]
    table[:,:,:,2]+=delta*(scale*f.n0[ids,None,None])
    table[:,:,:,3]+=delta*before[ids,None,None]
    table[:,:,:,4]+=delta*(scale*((1-echo)*f.n0[ids,None,None]+echo*f.nn[ids,None,:])+after[ids,:,None])
    return table

def combined(ds,w,prices,alpha=.25,scale=.5,echo=.5,seed=None):
    b=source(ds)[0]
    f=controls(ds)
    order=np.zeros(len(b.i)) if seed is None else np.random.default_rng(seed).random(len(b.i))
    pilot=buy(b,order,round(.05*len(b.i)))
    before,after=values(b,f,priors(ds)[1],pilot)
    # N has seven possible symbols. Column 7 is only a numerical pseudocount.
    after=np.column_stack([after,before])
    groups=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(w.law[w.index[ids]],f,before,after,ids,alpha,scale,echo)
        groups.append(backup(table,prices))
    out=NS(one=np.vstack([g.one for g in groups]),two=np.vstack([g.two for g in groups]),
           later={a:np.vstack([g.later[a] for g in groups]) for a in (1,2)})
    return NS(tables=out,index=b.i,events=w.events,pilot=pilot)

def trial(ds,w,price=.007,frac=.4,nfrac=1.,chunk=256,adaptive=False,**kw):
    prices=np.array([4.412/14.1054,1.])*price
    c=combined(ds,w,prices,**kw)
    a,o=run(ds,c,frac,price,adaptive,nfrac,chunk)
    y=score(ds,a)
    return np.stack([(y['plan']-y[k]).sum(0) for k in ('myopic','simple','tight','eight','full')])
if __name__=='__main__':
    data=[hybrid_world(ds) for ds in sets[:3]]
    for alpha in [.1,.25,.5]:
        for scale in [.25,.5]:
            for echo in [0.,.5,1.]:
                z=np.stack([trial(ds,w,alpha=alpha,scale=scale,echo=echo) for ds,w in zip(sets,data)])
                print(alpha,scale,echo,'my',z[:,0].sum(1),'simple',z[:,1].sum(1),'tight',z[:,2].sum(1),'fine',z[:,4,0],flush=True)
