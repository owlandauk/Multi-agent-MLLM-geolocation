"""Non-parametric matching by the six direct replies only. Transfer paid geocodes."""
from distant29 import *
from scipy.sparse import csr_matrix,hstack
from sphere import distance3,embed
def features31(b,s,names,extra=True):
    n=len(s.i)
    def counts(y,mask,size):
        _,code=np.unique(y,return_inverse=True)
        code=code.reshape(mask.shape)
        i,j=np.where(mask)
        mat=csr_matrix((np.ones(len(i)),(i,code[i,j])),shape=(n,int(code.max())+1))
        mat.data=np.sqrt(mat.data)
        idf=np.log((10+n)/(10+np.asarray((mat>0).sum(axis=0)).ravel()))
        return mat.multiply(size*np.sqrt(idf.clip(.05)))
    w=names[:,:6]
    c=s.cc[:,:6]
    valid=s.ok[:,:6]
    blocks=[counts(w,valid&(w!=''),1.)]
    if extra:
        cells=prior9(b,s,750)[:,:6]
        blocks.extend([counts(c,valid&(c!=0),.5),counts(cells,valid,.75)])
    mat=hstack(blocks).tocsr()
    l2=np.sqrt(np.asarray(mat.multiply(mat).sum(1))).clip(1.e-9)
    return mat.multiply(1./l2).tocsr()
def nearest31(mat,mask,k=24):
    idx=np.flatnonzero(mask)
    ref=mat[idx].T.tocsr()
    y=[];z=[]
    for j in range(0,mat.shape[0],320):
        block=mat[j:j+320]
        sim=(block@ref).toarray()
        src=(idx>=j)&(idx<j+block.shape[0])
        sim[idx[src]-j,np.flatnonzero(src)]=-1.
        chosen=np.argpartition(sim,-k,axis=1)[:,-k:]
        y.append(idx[chosen])
        z.append(np.take_along_axis(sim,chosen,axis=1).clip(0,1))
    return np.vstack(y),np.vstack(z)
def support31(b,s,names,extra=True):
    mat=features31(b,s,names,extra)
    neighbors,sim=nearest31(mat,s.spec[:,6])
    assert not np.any(neighbors==s.i[:,None])
    pts=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    proxy=pts[neighbors,6]
    d=np.nan_to_num(6371*np.arccos(np.clip(pts@proxy.swapaxes(1,2),-1,1)),nan=1.e6)
    weight=(sim**4)
    w=weight/(2.+weight.sum(1,keepdims=True))
    def score(r):return ((d<r)@w[:,:,None])[:,:,0]
    return np.stack([score(r) for r in (200,750,2500)],2)
def scan31(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    protect=s.spec[:,7]&(D[i,k,7]<200)
    total=(D[:,:,:6]<200).sum(2)
    safe=~((D[i,k,None]<=2500)&(D>2500)&ok[:,None]).any(2)
    sup=support31(b,s,names)
    out={}
    for tag,score in [('near',sup[:,:,0]),('far',sup[:,:,2]),('all',sup.mean(2))]:
        j=np.where(ok,score,-1e8).argmax(1)
        gap=D[i,j,k];gain=score[i,j]-score[i,k]
        for label,valid in [('raw',k<6),('weak',~protect),('g',k==6),('more',total[i,j]>total[i,k]),('low',~s.spec[:,7])]:
            for tier,use in [('regional',(gap<=2500)&safe[i,j]),('far',gap>2500)]:
                for cut in [.1,.25,.5]:
                    out[tag,label,tier,cut]=np.where((gap>200)&(gain>cut)&valid&use,j,k)
    return out
if __name__=='__main__':show29(run29(scan31))
