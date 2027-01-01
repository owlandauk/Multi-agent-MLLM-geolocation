from country27 import *
def local(b,s,k):
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    ok=z[4]
    spread,d,count=footprint(b,s)
    conf=count/(count+30)
    agree=(s.cc[:,:,None]==s.cc[:,None,:])&(s.cc[:,:,None]>0)&s.ok[:,None]
    n=agree[:,:,:6].sum(2)
    same=agree[:,:,6]
    small=np.exp(-spread/750)
    prior=conf*(1-small)
    score=(s.H+(n*.2)+.5*same)
    out={}
    for tag,w in [('agree',score),('pure',s.H),('broad',score*prior),('local',score*small),('common',n/6),('strong',s.H+same*.25)]:
        for rank,h in [('rating',m+f),('mid',m),('combined',m+2*w)]:
            high=w>w[i,k,None]+.25
            scope=ok&high&(D[i,k]>200)&(D[i,k]<=2500)
            j=np.where(scope,h,-1.e8).argmax(1)
            use=scope[i,j]&((D[i,j,:6]<=200).sum(1)>(D[i,k,:6]<=200).sum(1))
            protect=~((D[i,k]<=2500)&(D[i,j]>2500)&ok).any(1)
            for label,valid in [('raw',k<6),('coarse',~s.spec[:,7]),('any',i>=0),('g',k==6)]:
                out[tag,rank,label]=np.where(use&valid&protect,j,k)
    return out
if __name__=='__main__':screen25(local)
