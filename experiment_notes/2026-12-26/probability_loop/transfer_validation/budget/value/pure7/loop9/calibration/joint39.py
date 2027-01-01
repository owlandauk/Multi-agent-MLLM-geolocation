from contrast39 import *
def revision39(b,s,old,inputs,g,pts,wt,sl=True,dst=True,variants=False):
    i,D=s.i,s.D
    k=np.where(old>=20,old-20,np.where(old>=14,old-14,old))
    valid=layers(s)[4]
    active=s.v&~s.spec[:,7]&(wt.sum(1)>0)
    pos=np.where(valid[:,:,None],b.P,np.nan)
    point=points37(b,inputs,g)[i,old]
    finish,m,f,mat,z,oldx=terms(s,sl,dst)
    d=geo(pos[:,:,None],pts[:,None])
    support=((d<=200)*wt[:,None]).sum(2)
    delta=4*support
    j=finish(f+delta,m+.5*delta)
    scope=(D[i,j,k]>200)&(D[i,j,k]<=2500)&(D[i,j,oldx]>200)&active
    changed=np.where(scope,j,old)
    before=geo(point[:,None],pos)
    after=d[:,:,0]
    def gain(r):return (after<=r).sum(1)-(before<=r).sum(1)
    def safe(r):return ~((before<=r)&(after>r)).any(1)
    shift=geo(point,pts[:,0])
    close=active&(shift>25)&(shift<=200)&(gain(200)>0)&safe(750)&safe(2500)
    duo=active&(shift>750)&(shift<=2500)&(geo(pts[:,0],pts[:,1])<=750)&(gain(750)>=0)
    extra=active&(shift>200)&(shift<=750)&~s.text[i,k]
    if variants:
        out={}
        for tag,move in [('none',close),('pair',close|duo),('full',close|duo|extra),('weak',close|extra)]:
            for name,guard in [('safe',safe(2500)),('all',i>=0),('coverage',gain(2500)>=0),('direct',k<6)]:
                out[tag,name]=np.where(move&guard,27,changed)
        return out
    return np.where((close|duo|extra)&safe(2500),27,changed)
if __name__=='__main__':
    y=evalcity(lambda b,s,k,w,inp,g,old,pts,wt,match:revision39(b,s,old,inp,g,pts,wt,variants=True))
    for k,v in y.items():print(k,v[:2].sum(1),v[2],v[3:].sum(0))
