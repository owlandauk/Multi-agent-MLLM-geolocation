from local34 import *
def hubs35(b,s,names):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    w=np.where(valid,names,'')
    pt=np.where(valid[:,:,None],b.P,0.)
    def ids(values):
        _,c=np.unique(values,return_inverse=True)
        return c.reshape(valid.shape)
    def count(c):
        good=valid[:,:6]
        hist=np.bincount(c[:,:6][good],minlength=int(c.max())+1)
        return hist[c]-((c[:,:,None]==c[:,None,:6])&good[:,None]).sum(2)
    num=ids(np.round(pt[:,:,0]*1000)*1000000+np.round(pt[:,:,1]*1000))
    code=ids(w)
    joint=ids(num.astype(np.int64)*(code.max()+1)+code)
    asked=count(code)*(w!='')
    seen=count(num);literal=count(joint)*(w!='')
    alternate=(seen-literal)*(w!='')
    ambiguous=asked-literal
    general=seen/(seen+5)
    named=asked/(asked+5)
    fake=alternate/(seen+5)
    shift=ambiguous/(asked+5)
    consistent=literal/(seen+asked-literal+5.)
    return dict(raw=general,label=named,confusion=fake,shift=shift,cross=named-general,
                verified=consistent, specific=named-fake,delta=shift-fake)
def apply35(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,old=terms(s)
    out={}
    for tag,h in hubs35(b,s,names).items():
        for power in [-.5,.5]:
            extra=(mat*np.expm1(power*h[:,None])).sum(2)
            j=finish(f+extra,m+.5*extra)
            gap=D[i,k,j]
            scope=D[i,old,j]>200
            protect=s.spec[:,7]&(D[i,k,7]<200)
            for name,gate in [('far',gap>2500),('near',(gap>200)&(gap<=2500)),('inner',(gap>200)&(gap<=2500)&~protect),('g',(gap>200)&(k==6)),('raw',(gap>200)&(k<6))]:
                out[tag,power,name]=np.where(scope&gate,j,k)
    return out
if __name__=='__main__':
    y=assay33(apply35);report34(y);summary33(y)
