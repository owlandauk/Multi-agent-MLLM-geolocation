from neighborhood import *
from latent13 import evidence13
def refine23(b,s,k,g):
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    valid=z[4]
    delta=evidence13(b,s,g)[:,:,1:]
    word=np.where(s.ok,g.named,'')
    extras=np.where(s.v[:,None],g.keys[:,1:],'')
    fresh=(extras!='')&(extras!=word[:,7,None])
    shape=np.where(fresh[:,None],delta,1.e6)
    close=shape.min(2)
    name=(word[:,:,None]==extras[:,None])&fresh[:,None]
    agree=(close<=200)|name.any(2)
    shared=(agree&valid).sum(1)
    strength=1/(1+(close/200)**2)
    result={}
    for label,x in [('fresh',strength),('agree',agree.astype(float)),('all',1/(1+(delta.min(2)/200)**2)),('word',name.any(2).astype(float))]:
        for tag,w in [('mass',x),('vote',(mat*x[:,None]).sum(2)),('medium',((D<=750)*x[:,None]).max(2))]:
            end=finish(f+w,m+w)
            gap=D[i,k,end]
            alternative=(D[i,old,end]>200)&(gap>200)
            for key,gate in [('far',gap>2500),('near',gap<=2500),('raw',k<6),('weak',~s.spec[:,7])]:
                result[label,tag,key]=np.where(alternative&gate,end,k)
        # When V mentions another local city and at least one numeric prediction
        # supports that change, reconsider the previous active point.
        for r in [200,750]:
            candidates=valid&(x>=.5)
            j=np.where(candidates,m+f,-1e8).argmax(1)
            use=candidates[i,j]&(x[i,k]<.5)&(D[i,k,j]>25)&(D[i,k,j]<=r)
            for key,gate in [('all',i>=0),('raw',k<6),('weak',~s.spec[:,7]),('many',shared>=2)]:
                result[label,r,key]=np.where(use&gate,j,k)
    return result
if __name__=='__main__':
    y=assay21(lambda b,s,k:refine23(b,s,k,geoinfo(next(ds for ds in DEV if cohort7(ds) is b))))
    for k,v in sorted(y.items(),key=lambda x:-x[1].sum())[:6]:print(k,v[:2].sum(1),v[2:].sum(0))
