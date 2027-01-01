from names33 import *
def shared33(s,names,sl=True,dst=True):
    valid,w,freq,rep,rarity,diff,unique,stats=info33(s,names)
    mass=(w!='')/rep.clip(1)
    n=mass[:,9:].sum(1,keepdims=True)
    d=mass[:,:9].sum(1,keepdims=True)
    def support(r):
        dr,hr,nr=stats(r)
        a=dr+hr
        core=np.minimum(a,nr)
        left=opinion(a,d,sl);right=opinion(nr,n,sl)
        confidence=combine(left,right,dst)
        overlap=left[0]*right[0]
        clash=left[0]*right[1]+left[1]*right[0]
        return dict(core=core,consensus=core*confidence,ignorance=core*(1-clash),product=core*overlap,full=confidence,excess=core*(1+confidence))
    return support(750),support(2500)
def variants(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    x,y=shared33(s,names)
    out={}
    finish,m,f,mat,z,old=terms(s)
    for name in x:
        for mode,delta in [('wide',2*y[name]),('paired',x[name]+y[name]),('zone',x[name])]:
            j=finish(f+delta,m+.5*delta)
            gap=D[i,k,j]
            scope=(D[i,j,old]>200)&(gap>200)&s.n
            for key,gate in [('g',k==6),('near',gap<=2500),('local',(gap<=2500)&~(s.spec[:,7]&(D[i,k,7]<200))),('far',gap>2500)]:
                out[name,mode,key]=np.where(scope&gate,j,k)
    return out
if __name__=='__main__':
    y=assay33(variants);summary33(y)
    for k,v in y.items():
        if v[2].sum()>=6 and v[3:].sum()>=4:print(k,v[:2].sum(1),v[2],v[3:].sum(0))
