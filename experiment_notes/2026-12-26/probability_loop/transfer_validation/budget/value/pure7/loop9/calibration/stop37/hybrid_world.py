from spatial_world import *
from spatial_precision import hybrid
from route_bellman import run,score

@lru_cache(None)
def component(ds):
    b,pos=source(ds)
    dist=geo(pos[:,:,None],b.P[:,None])
    return hybrid(b,spatial(b),dist)
@lru_cache(None)
def empirical(ds,events,mode):
    target='complete' if ds=='disjoint' else ds
    hist=[]
    for k in sets[:3]:
        if k==target:continue
        feat,symbol,u,g,tie=cases(k,events,1.,True,'mixture')
        local,regional,far=component(k)
        reg=regional if mode=='name' else u if mode=='all' else .5*(u+regional)
        hist.append((feat,symbol,local,far[:,None]*(reg-local),g,tie))
    feat,z,u,delta,g,tie=map(np.concatenate,zip(*hist))
    blocked=cohort7(target)
    keep=~(np.isin(g,blocked.group)|np.isin(tie,blocked.tie))
    query=features(initial(cohort7(ds)))
    unique,index=np.unique(query,axis=0,return_inverse=True)
    y=np.column_stack([np.ones(len(z)),u,delta])[keep]
    feat=feat[keep];z=z[keep]
    def counts(col,size):
        c=np.zeros((size,64,9))
        np.add.at(c,(col,z),y)
        return c
    law=counts(np.zeros_like(z),1)/len(z)
    for col,test in zip(feat.T,unique.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        law=(c+24*law)/(c[:,:,0].sum(1)[:,None,None]+24)
    law[:,:,0]+=1e-12
    law/=law[:,:,0].sum(1)[:,None,None]
    return law.reshape(-1,8,8,9),index.ravel()
def hybrid_world(ds,events='reply',level=.125,mode='name'):
    law,index=empirical(ds,events,mode)
    out=law[:,:,:,:5].copy()
    out[:,:,:,1:]+=level*law[:,:,:,5:]
    return NS(law=out,index=index,events=events)
if __name__=='__main__':
    from contrast_bellman import compare
    for events in ['reply','move']:
        for level in [.025,.05,.1,.2]:
            for price in [.003,.007]:
                z=np.stack([compare(hybrid_world(ds,events,level),ds,price=price) for ds in sets[:3]])
                print(events,level,price,'my',z[:,0].sum(1),'simple',z[:,1].sum(1),'tight',z[:,2].sum(1),'fine',z[:,4,0],flush=True)
