from locked11 import *
def cooccur(b,s,city=False):
    # Context-only conditional relative frequency. Exclude all within-image
    # pair contributions from the counts used to score that image.
    cc=prior9(b,s,750) if city else s.cc
    n=int(cc.max()+1)
    direct=cc[:,:6]
    pair=direct[:,:,None]*n+direct[:,None,:]
    valid=s.ok[:,:6]
    mask=valid[:,:,None]&valid[:,None,:]&~np.eye(6,dtype=bool)
    ids=pair[mask]
    hist=np.bincount(ids,minlength=n*n).reshape(n,n)
    rows=hist.sum(1)
    # Country x candidate country co-occurrences leave out this case.
    count=((cc[:,:,None]==direct[:,None])&valid[:,None]).sum(2)
    same=(cc[:,:,None]==cc[:,None,:])
    joint=hist[cc[:,:,None],cc[:,None,:]]-count[:,:,None]*(count[:,None,:]-same)
    denom=rows[cc]-count*(valid.sum(1)-1)[:,None]
    return same,joint,denom
def likelihood(b,s,city,alpha=30):
    same,h,m=cooccur(b,s,city)
    base=(m+1.)/(30*len(b.i))
    prob=(h+alpha*base[:,None])/(m[:,:,None]+alpha)
    ratio=np.log(prob/base[:,None])
    return same,ratio

def test(b,s):
    i,D,a=s.i,s.D,s.a
    k=final(b,s)
    finish,m,f,mat,z,old=terms(s)
    out={'base':k}
    for geo in [False,True]:
        same,r=likelihood(b,s,geo)
        mask=z[5]
        for tag,w in [('same',r),('other',r*(~same)),('compatible',r.clip(0,4)),('negative',r.clip(-4,0))]:
            adj=(w*mask[:,None]).sum(2)
            for scale in [.25,.5,1.]:
                j=finish(f+scale*adj,m+.25*scale*adj)
                for label,use in [('far',D[i,j,k]>2500),('near',(D[i,j,k]>200)&(D[i,j,k]<=2500))]:
                    out[str(int(geo))+tag+str(scale)+label]=np.where(use,j,k)
    return out
if __name__=='__main__':
    y=screen9(test)
    disp({k:v-y['base'] for k,v in y.items() if (v-y['base'])[2].sum()>=5 and (v-y['base'])[1].sum()>=-5 or (v-y['base'])[2,4]>=10})
