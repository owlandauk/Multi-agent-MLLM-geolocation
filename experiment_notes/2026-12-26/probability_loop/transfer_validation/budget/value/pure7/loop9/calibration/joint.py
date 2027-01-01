from sky import *
def variants(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    a=contrasts(b,s,750)
    bias=.5*a['diffuse']+.25*correction(s)
    delta=(mat*np.expm1(bias[:,None])).sum(2)
    j=finish(f+delta,m+.5*delta)
    use=(D[i,j,k]>2500)&(D[i,j,old]>200)
    y=np.where(use,j,k)
    out={'global':y}
    for key in ['outlier','residual','diffuse']:
        for power in [.5,1.]:
            adj=(mat*np.expm1(power*a[key][:,None])).sum(2)
            v=finish(f+adj,m+.5*adj)
            change=(D[i,v,k]>200)&(D[i,v,k]<=2500)&(D[i,v,old]>200)
            loss=(D[i,k]<=2500)&(D[i,v]>2500)&s.ok
            guarded=(D[:,6,7]<=200)&s.spec[:,6]&s.spec[:,7]
            for label,valid in [('safe',~loss.any(1)),('direct',k<6),('near',D[i,k,v]<=750),
                                ('loose',~s.spec[:,7]),('uncertain',~s.text[i,k]),('free',~guarded)]:
                out[key,power,label]=np.where(~use&change&valid,v,y)
    return out
if __name__=='__main__':
    y=assay(variants)
    for k,v in y.items():
        total=v[2:].sum(0)
        if total[2]>=3 and total[4]>10 and v[:2].sum(1).min()>=0:print(k,v[:2].sum(1),total)
