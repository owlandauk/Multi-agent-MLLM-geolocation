from bias import *
from gaz import geoinfo

def targeted(s,sl=1,dst=1):
    finish,m,f,mat,z,k=terms(s,sl,dst)
    w=(mat*(np.exp(-1.*(~s.text[:,None]))-1)).sum(2)
    j=finish(f+w,m+w*.5)
    return np.where(s.text[s.i,k],k,j),m+w*.5,f+w,z

def local(s):
    k,m,f,z=targeted(s)
    i,D,a=s.i,s.D,s.a
    valid=s.text&z[4]
    no=~s.text[i,k]
    count=(D[:,:,:6]<200).sum(2)
    out={'base':k}
    for tag,w in [('mid',m),('broad',f),('n',count+.1*m),('joint',m+f)]:
        for r in [200,750,2500,20000]:
            cand=np.where(valid&(D[i,k]<=r),w,-1e8).argmax(1)
            use=no&valid[i,cand]&(D[i,k,cand]<=r)
            out[tag+str(r)]=np.where(use,cand,k)
    return out
def local2(b,s):
    j,m,f,z=targeted(s)
    valid=s.text&z[4]
    i,D,a=s.i,s.D,s.a
    count=(D[:,:,:6]<200).sum(2)
    no=~s.text[i,j]
    out={'base':j}
    for tag,sc in [('text',s.text),('specific',s.spec&s.text),('freq',s.text*(1-popularity(s.cc))),('near',((D<200)*s.text[:,None]).sum(2))]:
        for w in [.5,1,2]:
            score=m+w*sc
            cand=np.where(z[4],score,-1e8).argmax(1)
            for r in [750,2500]:
                use=no&valid[i,cand]&(D[i,j,cand]<=r)
                out[tag+str((w,r))]=np.where(use,cand,j)
    return out
if __name__=='__main__':
    y=screen9(lambda b,s:local(s))
    disp(y)
    y=screen9(local2)
    disp({k:v for k,v in y.items() if v[2].sum()>=55})
