"""Cross-family witnesses for shared-error stress testing. No reference coordinates."""
from stress42 import *
from spatial_world import features, symbols, spatial, cohort7
from transfer42 import adjust,alias
from shadow42 import reprice,prices42

@lru_cache(None)
def witnesses(ds,focus):
    b,pos=source(ds)
    x=initial(b)
    paid=b.i>=0
    z=8*symbols(b,pos,1,paid,'reply')+symbols(b,pos,2,paid,'reply')
    weights=spatial(b)
    # G and N are name answers; do not let either corroborate the other.
    # D is the direct coordinate family and V the hierarchy.
    families=np.array([0]*6+[1,2,-1]+[1]*5)
    dist=geo(pos[:,:,None],b.P[:,None])
    radii=[200,2500] if focus else [1,25,200,750,2500]
    kernels=np.nan_to_num(sum(1/(1+(dist/r)**2) for r in radii)/len(radii))
    changes=[]
    for excluded in [1,2,(1,2)]:
        w=weights*(~np.isin(families,excluded))
        w=w/w.sum(1,keepdims=True).clip(1.e-10)
        values=(kernels*w[:,None]).sum(2)
        changes.append(values-values[:,0:1])
    # Each query can only be supported by witnesses from other prompt families.
    loss=np.column_stack([np.zeros(len(b.i)),changes[0][:,1],changes[1][:,2],changes[2][:,3]])
    return features(x),z,loss,b.group,b.tie

@lru_cache(None)
def stress_world(ds,focus):
    target='complete' if ds=='disjoint' else ds
    feat,z,change,g,tie=map(np.concatenate,zip(*(witnesses(k,focus) for k in sets[:3] if k!=target)))
    blocked=cohort7(target)
    keep=~(np.isin(g,blocked.group)|np.isin(tie,blocked.tie))
    query=features(initial(cohort7(ds)))
    unique,index=np.unique(query,axis=0,return_inverse=True)
    y=np.column_stack([np.ones(len(z)),change])[keep]
    feat=feat[keep];z=z[keep]
    def counts(col,size):
        c=np.zeros((size,64,5))
        np.add.at(c,(col,z),y)
        return c
    law=counts(np.zeros_like(z),1)/len(z)
    for col,test in zip(feat.T,unique.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        law=(c+24*law)/(c[:,:,0].sum(1)[:,None,None]+24)
    w=world42(ds)
    law=law.reshape(-1,8,8,5)
    np.testing.assert_array_equal(index.ravel(),w.index)
    np.testing.assert_allclose(law[...,0],w.law[...,0],atol=1.e-9)
    return law[...,1:]

def cross(ds,focus=False,weight=.1,mode='down',price=0.):
    w=world42(ds)
    b=source(ds)[0]
    witness=stress_world(ds,focus)
    f,pilot,_,_=inputs(ds)
    chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=table42(ds,ids)
        disagreement=witness[w.index[ids]]-(table[...,1:]-table[...,1:2])
        if mode=='down':disagreement=np.minimum(0.,disagreement)
        table[...,1:]+=weight*disagreement
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=pilot,first=merge('first'),
         p={a:w.law[...,0].sum(3-a)[w.index] for a in (1,2)})
    c=adjust(c,.0025*alias(initial(b))['swing'],[1],'N')
    return reprice(c,price*prices42(ds,c))

if __name__=='__main__':
    for focus in [False,True]:
        for mode in ['down','mix']:
            for weight in [.05,.125,.25]:
                data=[]
                for ds in sets:
                    c=cross(ds,focus,weight,mode)
                    a,o=controls42(ds,c)
                    y=score(ds,a)
                    data.append([(y['plan']-y[k]).sum(0) for k in ['myopic','one_adv','tight','eight']])
                z=np.array(data)
                print(focus,mode,weight,'my',z[:,0].sum(1),'matched',z[:,1].sum(1),'tight',z[:,2].sum(1),'dis8',z[3,3],flush=True)
