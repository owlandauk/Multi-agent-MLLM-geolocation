"""Model missing responses separately from disagreement between valid locations."""
from opportunities50 import *
from paired48 import quantify
from candidate_stop37 import initial
from spatial_world import features
from check import geoinfo

def traits(b):
    valid=np.isfinite(b.P[:,1:6,0])
    count=valid.sum(1)
    g=b.spec[:,6]&b.text[:,6]
    joint=(b.D[:,1:6,6]<=200)&valid
    # Probability of another failure vs unresolved name evidence. Missing draws
    # cannot vote against the greedy name. Jeffreys prior for valid counts.
    fail=(5.5-count)/6
    support=(joint.sum(1)+.5)/(count+1)
    return NS(fail=fail,support=support,has=g,count=count)

@lru_cache(None)
def empirical(ds):
    src='complete' if ds=='disjoint' else ds;block=source(src)[0];rows=[]
    def codes(b):
        t=traits(b)
        g=t.has.astype(int)
        a=g*6+t.count
        c=a*3+np.searchsorted([.25,.75],t.support)
        return np.stack([g,a,c,c*2+(b.D[:,0,6]<=750)],1)
    for name in sets[:3]:
        if name==src:continue
        b=source(name)[0]
        keep=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        assert not np.isin(b.group[keep],block.group).any() and not np.isin(b.tie[keep],block.tie).any()
        ok=b.spec[keep,9:]&b.text[keep,9:]
        close=(b.D[keep,9:,:7]<=200).any(2)
        named=(b.D[keep,9:,6]<=200)
        links=(b.D[keep,9:,9:]<=200)&ok[:,None]&ok[:,:,None]
        # Independent votes require a spatially distinct cluster of >=2 N samples.
        cluster=links.sum(2)>=2
        confirm=(cluster&named).any(1)
        new=(cluster&~close).any(1)
        common=(cluster&close&~named).any(1)
        observations=np.column_stack([np.ones(len(ok)),confirm,new,common,ok.mean(1)])
        rows.append((codes(b)[keep],observations))
    f,y=map(np.concatenate,zip(*rows))
    x=codes(source(ds)[0]);mu=y.mean(0)
    for col,test in zip(f.T,x.T):
        c=np.zeros((max(col.max(),test.max())+1,y.shape[1]))
        np.add.at(c,col,y)
        mu=(c[test]+32*mu)/(c[test,:1]+32)
    return mu[:,1:].T

def predictors(ds):
    b=source(ds)[0];t=traits(b)
    confirm,novel,shared,valid=empirical(ds)
    # A name prompt can supply missing observations or verify an isolated G.
    unresolved=t.fail*(1-t.support)
    return dict(missing=t.fail,gap=unresolved,verify=unresolved*confirm,
          novel=unresolved*(novel+shared),rescue=t.fail*valid,
          noG=t.fail*(~t.has),withG=unresolved*t.has)

def test(ds):
    w=inputs48(ds);b=source(ds)[0];m=solve(ds,w)
    ar={}
    for k,s in predictors(ds).items():
        # Add one-scale 5% recovery prior discounted by opportunity.
        ar[k]=control(ds,w,w.tables.two[:,0]+.01*s,w.tables.later[1])
    h=evaluation(ds)[0]
    return {k:np.r_[sum(q!=m),(h[q,b.i]-h[m,b.i]).sum(0)] for k,q in ar.items()}
if __name__=='__main__':
    data=[test(ds) for ds in sets]
    for k in data[0]:
        z=np.stack([r[k] for r in data])
        print(k,z[:,0],z[:,3],z[:,1:].sum(1),z[3,1:])
