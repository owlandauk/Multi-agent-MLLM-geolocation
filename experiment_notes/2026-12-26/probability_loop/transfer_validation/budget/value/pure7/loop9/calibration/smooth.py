from sky import *
def variants(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D=s.i,s.D
    n=(D[:,:6,:6]<750).sum(2)
    raw=np.stack([n>=4,n<=1],2).astype(float)
    hist=maps(b,s,750,raw)
    counts=raw[s.ok[:,:6]].mean(0)
    bias=counts[0]/counts.sum()
    effective=hist.sum(2)
    w=(hist[:,:,0]-bias*effective)/(effective+30.)
    country=correction(s)
    out={}
    for tag,a in [('global',w),('residual',w-country),('modest',w*(1.-abs(country))),('product',w*(w*country>=0)),('added',w+.5*country),
                  ('shrink',w*effective/(effective+100)),('weak',w*(1.-s.text*.5)),('reliable',w*(.5+.5*s.text))]:
        for power in [.5,1.,1.5]:
            adj=(mat*np.expm1(power*a[:,None])).sum(2)
            j=finish(f+adj,m+.5*adj)
            use=(D[i,j,k]>2500)&(D[i,j,old]>200)
            out[tag,power]=np.where(use,j,k)
    return out
if __name__=='__main__':
    y=assay(variants)
    for k,v in y.items():
        total=v[2:].sum(0)
        if total[2]>=0 and total[4]>0:print(k,v[:2].sum(1),total)
