from neighborhood import *
from scipy.spatial import cKDTree
from sphere import embed
def spatial(b,s,r,units):
    xyz=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    grid=np.rint(np.nan_to_num(xyz)*6371/(r/4)).astype(np.int32)
    cells,key=np.unique(grid.reshape(-1,3),axis=0,return_inverse=True)
    key=key.reshape(s.ok.shape)
    valid=s.ok[:,:7]
    h=np.zeros((len(cells),units.shape[-1]))
    np.add.at(h,key[:,:7][valid],units[valid])
    dist=cKDTree(cells).sparse_distance_matrix(cKDTree(cells),12.,output_type='coo_matrix')
    dist.data=np.exp(-.5*(dist.data/4)**2)
    result=(dist.tocsr()@h)[key]
    within=grid[:,:,None]-grid[:,None,:7]
    d=(within*within).sum(3)
    weight=np.where(d<=144,np.exp(-d/32),0.)*valid[:,None]
    return np.maximum(result-weight@units,0)

def ratio23(b,s,r):
    D=s.D
    n=(D[:,:7,:6]<=750).sum(2)
    d=np.arange(7)<6
    g=(~d)&s.spec[:,:7]
    sampled=(np.arange(7)>0)&d&s.ok[:,:7]
    numeric=d&s.ok[:,:7]
    weak=n<=d.astype(int)
    high=n>=4
    raw=np.stack([g,numeric,g&weak,numeric&weak,g&high,numeric&high,sampled,(np.arange(7)==0)&s.ok[:,:7]],2).astype(float)
    hist=spatial(b,s,r,raw)
    counts=raw.sum((0,1))
    out={}
    for name,i,j in [('all',0,1),('weak',2,3),('high',4,5),('greedy',7,6),('gmode',4,2),('gnoise',2,1),('dual',4,3)]:
        rate=counts[i]/(counts[i]+counts[j])
        total=hist[:,:,i]+hist[:,:,j]
        out[name]=(hist[:,:,i]-total*rate)/(total+15)
    return out
def test(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    out={}
    for r in [200,750]:
        for tag,w in ratio23(b,s,r).items():
            for strength in [1.,-1.]:
                delta=(mat*np.expm1(strength*w[:,None])).sum(2)
                j=finish(f+delta,m+.5*delta)
                gap=D[i,j,k]
                guard=s.spec[:,7]&(D[i,k,7]<200)
                for label,use in [('mid',(gap<=2500)&~guard),('far',gap>2500),('g',k==6)]:
                    out[r,tag,strength,label]=np.where((D[i,j,old]>200)&(gap>200)&use,j,k)
    return out
if __name__=='__main__':
    y=assay21(test)
    for k,v in sorted(y.items(),key=lambda x:-x[1].sum())[:6]:print(k,v[:2].sum(1),v[2:].sum(0))
