from buffer import *

def restore(s,k,r,only=False):
    i,D,a=s.i,s.D,s.a
    x=k.copy()
    for j in (6,7):
        good=s.spec[:,j]&(D[i,k,j]<=r)
        if only:good&=k!=s.k
        if j==6:good&=(x!=7)
        x=np.where(good,j,x)
    return x

def revert(s,k=0):
    local,h,ex,cc,fine=layers(s)
    far=np.where(fine,local+2*h+4*cc,-1.e8)
    dst=np.where(fine,local+h,-1.e8)
    c=midfar(s,dst,far)
    i,D=s.i,s.D
    return np.where((D[i,c,s.k]<=2500)&(ex[i,s.k]-ex[i,c]>1),s.k,c)
def res(s):
    k=revert(s)
    y={'base':k}
    for r in [25,100,200,500]:
        y['near'+str(r)]=restore(s,k,r,True)
        y['full'+str(r)]=restore(s,k,r)
    i,D,a=s.i,s.D,s.a
    fine=features(s)[1]
    local,h,ex,country,fine=layers(s)
    for r in [50,100,200,250]:
        score=((D<=r)*fine[:,None]).sum(2)
        sc=score+.2*local+.1*fine+.3*s.spec
        cand=sc.argmax(1)
        for t in (0,1):
            valid=(D[i,cand,k]>200)&(D[i,cand,k]<=750)&(score[i,cand]>score[i,k]+t)
            y['city'+str(r)+'/'+str(t)]=np.where(valid,cand,k)
            y['weak'+str(r)+'/'+str(t)]=np.where(valid&(~s.spec[i,k]),cand,k)
    return y
if __name__=='__main__':disp(gains(res))
