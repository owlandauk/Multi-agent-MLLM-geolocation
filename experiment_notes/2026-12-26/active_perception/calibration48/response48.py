"""Estimate change probabilities from disjoint history without fitting correctness labels."""
from recourse48 import *
from spatial_world import features,initial
from scipy.spatial import cKDTree

def context(ds):
    b=source(ds)[0];d=b.D[b.i,b.a,:7]
    radii=np.array([1.,25.,200.,750.,2500.])
    # Before any optional queries. One bounded term per spatial scale.
    support=(d[:,:6,None]<=radii).mean(1)
    geocode=1/(1+(d[:,6,None]/radii)**2)
    raw=1/(1+(d[:,0,None]/radii)**2)
    textual=np.column_stack([b.spec[:,6],b.text[:,6],b.text[:,:6].mean(1)])
    return np.nan_to_num(np.concatenate([support,geocode,.5*raw,.5*textual],axis=1))

@lru_cache(None)
def memory(ds):
    # The forecast uses a separate donor pool for each target, excluding both IDs and authors.
    target='complete' if ds=='disjoint' else ds
    block=source(target)[0]
    rows=[]
    for src in sets[:3]:
        if src==target:continue
        b,p=source(src)
        ok=~(np.isin(b.tie,block.tie)|np.isin(b.group,block.group))
        if not ok.any():continue
        assert not np.isin(b.tie[ok],block.tie).any() and not np.isin(b.group[ok],block.group).any()
        event=np.stack([symbols(b,p,a,ok,'reply')[ok] for a in (1,2)],1)
        # Compare branch outputs to estimate how much an action can move the decoder.
        step=geo(p[ok][:,[0,0,1,2]],p[ok][:,[1,2,3,3]])
        rows.append((context(src)[ok],event,step,b.group[ok]))
    f,z,d,g=map(np.concatenate,zip(*rows))
    # Limit influence of a photographer represented in many donor episodes.
    _,idx,cnt=np.unique(g,return_counts=True,return_inverse=True)
    wt=1/np.sqrt(cnt[idx.ravel()])
    return f,z,d,wt

@lru_cache(None)
def impact(ds,scale='balanced'):
    # Posterior E[relative movement] from the actual geographic displacements in
    # a neighbourhood of similar free observations. No target outcomes are read.
    f,z,d,wt=memory(ds)
    u=1-1/(1+(np.nan_to_num(d)[...,None]/RADII)**2)
    if scale=='regional':u=u@np.array([.1,.2,.4,.2,.1])
    else:u=u.mean(2)
    tree=cKDTree(f)
    features=context(ds)
    blocks=[]
    for start in range(0,len(features),1024):
        dist,ind=tree.query(features[start:start+1024],k=min(len(f),128))
        w=wt[ind]/(.1+dist**2)
        w=w/w.sum(1,keepdims=True)
        avg=(u[ind]*w[...,None]).sum(1)
        # Borrow equivalent mass of 8/128 neighbours to stabilize rare replies.
        terms=[]
        for j in (0,1):
            values=np.stack([((z[ind,j]==k)*w) for k in range(8)],2)
            cond=(values*u[ind,j+2,None]).sum(1)
            terms.append((cond+avg[:,j+2,None]/16)/(values.sum(1)+1/16))
        blocks.append(np.column_stack([avg[:,:2],*terms]))
    tab=np.vstack(blocks)
    return tab[:,:2],{1:tab[:,2:10],2:tab[:,10:18]}

def diagnostic(ds):
    b,p=source(ds);w=inputs48(ds)
    m,o=replay(b,p,w,PRICES,CAP[ds],chunk=256)
    direct,cond=impact(ds)
    y=evaluation(ds)[0]
    print(ds,'donors',len(memory(ds)[0]))
    for a in (1,2):
        for first in (0,3-a):
            if first==0:ix=b.i;study=direct[:,a-1];util=w.tables.one[:,a-1]
            else:
                ix=b.i[o==first]
                event=symbols(b,p,first,o==first,'reply')[ix]
                study=cond[first][ix,event];util=w.tables.later[first][ix,event]
            d=y[a+first,ix]-y[first,ix]
            corr=np.corrcoef(study,(d!=0).mean(1))[0,1]
            print(first,'+',a,'n',len(ix),'impact corr',round(corr,3),'net',d.sum(0),'200 changed',(d[:,2]!=0).sum(),
                  'sum by impact', [int(d[j].sum()) for j in np.array_split(study.argsort(),4)],
                  'by util',[int(d[j].sum()) for j in np.array_split(util.argsort(),4)],flush=True)
if __name__=='__main__':
    for ds in sets:diagnostic(ds)
