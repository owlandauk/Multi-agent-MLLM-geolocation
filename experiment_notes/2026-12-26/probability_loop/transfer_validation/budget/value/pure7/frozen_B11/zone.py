from prior import *
def scorer(s):
    ok,fine,eq=features(s)
    i,D,a,k=s.i,s.D,s.a,s.k
    prob=prop(s)
    l,m,r,h=[1/(1+(D/r)**2) for r in (25,200,750,2500)]
    y={}
    for weight,prior in [(1.,(1-prob)),(1.5,(1-prob)**1.5)]:
        wr=ok*prior
        a1=fine[:,None]
        for j,mat in enumerate([a1*(m+r)+h,m+r+h,a1*(m+r)+2*h,
                                 a1*m+.5*(D<=750)+(D<=2500),a1*m+r+h, 
                                 (D<=2500)+.3*r+.3*m,
                                 (D<=2500)+.5*r+.5*m,
                                 h+.2*(r+m),m+.2*(r+h),a1*(l+m+r)+h,
                                 a1*m+2*(D<=2500)+r]):
            val=(mat*wr[:,None]).sum(2)
            if j not in {1,5,6,7}:val=np.where(fine,val,-1.e8)
            best=np.where(s.ok,val,-1.e9).argmax(1)
            far=D[i,k,best]
            for t,lo,hi in [('near',200,750),('mid',750,2500),('far',2500,1e5)]:
                y[str(weight)+'/'+str(j)+'/'+t]=np.where((far>lo)&(far<=hi),best,k)
    return y
if __name__=='__main__':
    y=tryit(scorer)
    for t in ['near','mid','far']:
        disp({k:v for k,v in y.items() if k.endswith(t) and k.startswith('1.0')})
