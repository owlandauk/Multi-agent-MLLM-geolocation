from neighborhood import *
def mutual(b,s,k,inputs):
    info,g,h=inputs
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    loc=np.where(ok[:,:,None],b.P,np.nan)
    word=info.named[:,:6]
    dist=geo(loc[:,:,None],g[:,None,:6])
    diff=geo(loc[:,:6],g[:,:6])
    present=np.isfinite(diff)&(word!='')
    finish,m,f,mat,z,old=terms(s)
    out={}
    for radius in [25,200,750]:
        match=present&(diff<=radius)
        bad=present&(diff>radius)
        def strength(mask):
            return (mat[:,:,:6]*mask[:,None]).sum(2)
        direct=1/(1+(D[:,:,:6]/200)**2)
        extra=np.nan_to_num(1/(1+(dist/200)**2))
        shift=(extra-direct*present[:,None]).sum(2)
        for tag,w in [('reliable',strength(match)),('penalty',-strength(bad)),('balanced',strength(match)-strength(bad)),('extra',extra.sum(2)),('shift',shift)]:
            if tag in ['extra','shift'] and radius!=200:continue
            for scale in [.25,.5]:
                j=finish(f+scale*w,m+.5*scale*w)
                gap=D[i,j,k]
                use=(D[i,j,old]>200)&(gap>200)
                prot=s.spec[:,7]&(D[i,k,7]<200)
                for label,valid in [('near',(gap<=2500)&~prot),('far',gap>2500),('raw',(k<6)&(gap<=2500)),('weak',(~s.spec[:,7])&(gap<=2500))]:
                    out[tag,radius,scale,label]=np.where(use&valid,j,k)
    return out
if __name__=='__main__':
    y=assay21(lambda b,s,k: mutual(b,s,k,lookup15(next(ds for ds in DEV if cohort7(ds) is b),b)))
    for k,v in sorted(y.items(),key=lambda x:-x[1].sum())[:6]:print(k,v[:2].sum(1),v[2:].sum(0))
