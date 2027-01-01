"""Two-step backup with asymmetric cost of introducing a new error after a reply."""
from net import *

@lru_cache(None)
def continuation(ds,damage=2.,importance=3.):
    b=source(ds)[0];e=episodes(ds)
    x=features(initial(b))
    uniq,index=np.unique(x,axis=0,return_inverse=True)
    wt=np.array([1.,1.,importance,1.,1.])
    # Compute gains and damage relative to the first purchased answer, not the
    # unqueried state. A common error unchanged by the second step earns zero.
    result={}
    for a in (1,2):
        step=e.delta[:,3]-e.delta[:,a]
        assert np.all(np.abs(step)<=1)
        good=(step>0)@wt/wt.sum()
        bad=(step<0)@wt/wt.sum()
        obs=e.z//8 if a==1 else e.z%8
        rows=np.column_stack([np.ones(len(obs)),e.wt*good,e.wt*bad])
        def tally(col,n):
            c=np.zeros((n,8,3))
            np.add.at(c,(col,obs),rows)
            return c
        law=tally(np.zeros(len(obs),int),1)/len(obs)
        for tr,te in zip(e.f.T,uniq.T):
            c=tally(tr,max(tr.max(),te.max())+1)[te]
            law=(c+48*law)/(c[:,:,0].sum(1)[:,None,None]+48)
        result[a]=((law[:,:,1]-damage*law[:,:,2])/(law[:,:,0]+.05))[index.ravel()]
    return result

def policy(ds,c,scale=.05,penalty=2.,imp=3.,direction='both',center=False,feedback=True):
    vals=continuation(ds,penalty,imp)
    later={}
    for a,v in vals.items():
        avg=(c.p[a]*v).sum(1,keepdims=True)
        if not feedback:v=avg
        if center:v=v-avg
        later[a]=c.tables.later[a]+(scale*v if direction in ('both',a) else 0)
    q=NS(**(vars(c)|dict(tables=NS(one=c.tables.one,later=later))))
    return reprice(q,np.zeros(2))

def trial(ds):
    b,pos=source(ds);m,old=freeze(ds);c=components(ds)
    base=hits(ds,old);table=scoring_table(ds)
    out={}
    for direction in ('both',1,2):
        for penalty in (1.,2.):
            for center in (False,True):
                for a in (.025,.05):
                    w=policy(ds,c,a,penalty,direction=direction,center=center)
                    k,o=replay(b,pos,w,PRICES,CAP[ds],chunk=256)
                    assert budget(k)==budget(m)
                    out[direction,penalty,center,a]=np.r_[(k!=m).sum(),(table[k,b.i]-base).sum(0)]
    print(ds,'done',flush=True)
    return out

if __name__=='__main__':
    data=[trial(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,1:].sum(1),z[:,3],z[3,1:])
