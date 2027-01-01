from duplicate17 import *
def detail(s,names,r=200):
    D=s.D
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    word=(names[:,:,None]==names[:,None,:])&(names[:,:,None]!='')
    named=(names[:,:,None]!='')&(names[:,None,:]!='')
    cross=(np.arange(14)<6)[:,None]!=(np.arange(14)<6)[None,:]
    both=ok[:,:,None]&ok[:,None,:]&cross
    independent=(D<=r)&~word&both
    return independent,named

def controls(name):
    b,s,k,t=development(name)
    names=np.where(s.ok,geoinfo(name).named,'')
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for radius in [25,200,750]:
        linked,known=detail(s,names,radius)
        for label,valid in [('any',linked),('named',linked&known),('missing',linked&~known),('specific',linked&s.spec[:,None,:]),('localized',linked&(D>=1.))]:
            pair=valid.any(2)
            for tag,group in [('both',True),('direct',np.arange(14)<6),('geo',np.arange(14)>=6)]:
                delta=(mat*(.5*pair*group)[:,None]).sum(2)
                end=finish(f+delta,m+.5*delta)
                use=(D[i,k,end]>2500)&(D[i,old,end]>200)
                out[radius,label,tag]=np.where(use,end,k)
    return quality(name,out,b,s,k)
if __name__=='__main__':inspect(controls)
