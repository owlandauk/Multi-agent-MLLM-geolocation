"""Estimate local concentration versus accidental suggestions from direct samples."""
from base import *
from scipy.spatial import cKDTree
from sphere import embed

def maps(b,s,r,units):
    # Equal weights per draw. Only the six unconditionally bought coordinates
    # are used to form the background. Discard the query's own contributions.
    coords=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    grid=np.rint(np.nan_to_num(coords)*6371/(r/4)).astype(np.int32)
    cells,key=np.unique(grid.reshape(-1,3),axis=0,return_inverse=True)
    key=key.reshape(s.ok.shape)
    valid=s.ok[:,:6]
    hist=np.zeros((len(cells),units.shape[-1]))
    np.add.at(hist,key[:,:6][valid],units[valid])
    dist=cKDTree(cells).sparse_distance_matrix(cKDTree(cells),12.,output_type='coo_matrix')
    dist.data=np.exp(-.5*(dist.data/4)**2)
    result=(dist.tocsr()@hist)[key]
    within=grid[:,:,None]-grid[:,None,:6]
    d=(within*within).sum(3)
    weight=np.where(d<=144,np.exp(-d/32),0.)*valid[:,None]
    return np.maximum(result-weight@units,0)

def contrasts(b,s,r=750):
    valid=s.ok[:,:6]
    D=s.D
    n=(D[:,:6,:6]<750).sum(2)
    tight=(D[:,:6,:6]<200).sum(2)
    anchor=D[:,:6,6]
    # The last contrast targets a single remote suggestion against an otherwise
    # consistent set, less affected by the population of ambiguous photographs.
    masks=np.stack([n>=4,n<=1,tight>=3,(anchor<750)&s.spec[:,6,None],
                    (anchor>2500)&s.spec[:,6,None],(n==1)&(n.max(1,keepdims=True)>=4),
                    (n>=4)&s.text[:,:6],~s.text[:,:6],valid],2).astype(float)
    hist=maps(b,s,r,masks)
    counts=masks[valid].mean(0)
    out={}
    for name,a,d in [('diffuse',0,1),('specific',6,7),('outlier',0,5),('verify',3,4),('residual',2,8)]:
        positive=hist[:,:,a]
        negative=hist[:,:,d]
        rate=counts[a]/(counts[a]+counts[d])
        centered=(positive-rate*(positive+negative))/(positive+negative+30.)
        out[name]=centered*s.ok
    return out

def choices(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for r in [200,750,2500]:
        for tag,w in contrasts(b,s,r).items():
            adj=(mat*np.expm1(w[:,None])).sum(2)
            j=finish(f+adj,m+.5*adj)
            gap=D[i,j,k]
            for label,valid in [('far',gap>2500),('near',(gap>200)&(gap<=2500))]:
                out[tag,r,label]=np.where(valid&(D[i,j,old]>200),j,k)
    return out
if __name__=='__main__':assay(choices)
