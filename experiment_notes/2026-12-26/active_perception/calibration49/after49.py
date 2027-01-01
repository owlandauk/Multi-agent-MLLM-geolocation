"""Refine N replies by posterior consistency within each coarse reply symbol."""
from unresolved49 import *
from candidate_stop37 import event_n
from spatial_world import features,initial
def score_signal(b,paid):
    # No prediction at unobserved positions. Pairwise concentration of five N,
    # specific rather than country answers, and compatibility with earlier views.
    j=b.i[paid];names=b.D[j,9:,9:]
    valid=b.spec[j,9:]&b.text[j,9:]
    d=b.D[j,9:,:7]
    n=valid.sum(1)
    per=np.where(valid[:,:,None]&valid[:,None,:],1/(1+(names/200)**2),0.)
    tight=(per.sum((1,2))-n)/20
    repeat=((d<=200).any(2)&valid).mean(1)
    clump=((names<=200)&valid[:,:,None]&valid[:,None,:]).sum(2).max(1)/5
    return np.stack([tight,repeat,clump,n/5],1)

@lru_cache(None)
def anticipate(ds):
    src='complete' if ds=='disjoint' else ds;block=source(src)[0];rows=[]
    for name in sets[:3]:
        if name==src:continue
        b=source(name)[0]
        keep=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        rows.append((features(initial(b))[keep],event_n(b,keep)[keep],score_signal(b,keep)))
    f,z,y=map(np.concatenate,zip(*rows))
    x=features(initial(source(ds)[0]))
    unique,index=np.unique(x,axis=0,return_inverse=True)
    values=np.column_stack([np.ones(len(z)),y])
    def counts(a,n):
        c=np.zeros((n,8,5));np.add.at(c,(a,z),values)
        return c
    law=counts(np.zeros_like(z),1)/len(z)
    for col,test in zip(f.T,unique.T):
        c=counts(col,max(col.max(),test.max())+1)[test]
        law=(c+24*law)/(c[:,:,0].sum(1)[:,None,None]+24)
    return (law[:,:,1:]/law[:,:,:1].clip(1.e-12))[index.ravel()]

def use(ds,w):
    # Buy all N according to the unchanged two-step plan; revise V priorities
    # only after observing N. Pilot V and N counts stay strictly unchanged.
    b,p=source(ds)
    n=take(w.tables.two[:,0],~w.pilot,b.tie,CAP[ds][0]).astype(bool)
    v=w.pilot
    base=w.tables.one[:,1].copy()
    a=event_n(b,n)[n]
    base[n]=w.tables.later[1][b.i[n],a]
    def decide(score):
        out=n+2*(v|take(score,~v,b.tie,CAP[ds][1]-int(v.sum())).astype(bool))
        assert budget(out)==CAP[ds]
        return out
    fixed=decide(base)
    predicted=anticipate(ds)[n,a]
    seen=score_signal(b,n)
    # Discount V continuation only for unexpectedly decisive N responses.
    result=dict(ordered=fixed)
    for k,j in enumerate(['tight','repeat','clump','specific']):
        price=base.copy()
        price[n]-=.01*(seen[:,k]-predicted[:,k])
        result[j]=decide(price)
    return result

def test(ds):
    b=source(ds)[0];w=inputs48(ds)
    masks=use(ds,w)
    masks['v47']=solve(ds,w)
    h=evaluation(ds)[0]
    for k,t in masks.items():
        d=h[t,b.i]-h[masks['v47'],b.i]
        print(ds,k,'diff',sum(t!=masks['v47']),'net',d.sum(0),d.sum(),flush=True)
if __name__=='__main__':
    for ds in sets:test(ds)
