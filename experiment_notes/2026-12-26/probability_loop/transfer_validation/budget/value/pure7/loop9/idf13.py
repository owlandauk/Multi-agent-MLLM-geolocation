from precision13 import *
def density(b,s,r=0):
    p=np.nan_to_num(np.where(s.ok[:,:,None],b.P,np.nan),nan=-999)
    if r:
        c=prior9(b,s,r)
    else:
        _,idx=np.unique(p.reshape(-1,2),axis=0,return_inverse=True)
        c=idx.reshape(s.ok.shape)
    valid=s.ok[:,:6]
    h=np.bincount(c[:,:6][valid],minlength=int(c.max())+1)
    f=h[c]-((c[:,:,None]==c[:,None,:6])&valid[:,None]).sum(2)
    return f
def querytests(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,old=terms(s)
    out={}
    for r in [0,5,50]:
        x=density(b,s,r)
        prob=x/len(i)/6
        common=(x>10)
        contrast=~common
        blank=~s.text
        direct=np.arange(14)<6
        modal=(np.abs(np.nan_to_num(b.P[:,:6])).sum(2)<1e-8)
        prior=np.log1p(x)/np.log(1+len(i))
        for tag,w in [('popular',-np.sqrt(prob)), ('discount',-.5*prior), ('specific',.5*contrast),('common',-.25*common),
                      ('fine',np.sqrt(prob)), ('absent',-prior*blank),('unknown',-prior*(~s.spec)),('ordinary',-.5*prior*direct)]:
            adj=(mat*np.expm1(w[:,None])).sum(2)
            j=finish(f+adj,m+.5*adj)
            fresh=np.where(D[i,old,j]>200,j,k)
            for label,gate in [('far',D[i,k,j]>2500),('near',(D[i,k,j]>200)&(D[i,k,j]<=2500)),('weak',~s.text[i,k]),('direct',k<6)]:
                out[(r,tag,label)]=score(b,np.where(gate,fresh,k),k)
    return out
if __name__=='__main__':
    data=[querytests(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,v in sorted(y.items(),key=lambda kv:-kv[1].sum()):
        if (v.sum(1).min()>=-2 and v[2].sum()>=3) or (v[:,4].min()>=-2 and v[2,4]>=12):print(k,v.ravel())
