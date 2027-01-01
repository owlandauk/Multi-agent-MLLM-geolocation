from votes import *
def features(s):
    i,D=s.i,s.D
    ok=s.ok.copy()
    ok[:,7]&=s.spec[:,7]
    isfine=s.spec.copy()
    isfine[:,:6]=True
    isfine=isfine&ok
    tag=s.cc
    eq=(tag[:,:,None]==tag[:,None,:])&(tag[:,:,None]!=0)
    return ok,isfine,eq

def adjust(s):
    ok,isfine,eq=features(s)
    i,D=s.i,s.D
    y={}
    for tag,w in [('same',[1]*14),('split',[1]*6+[2,2,0]+[1]*5),
            ('noV',[1]*7+[0,0]+[1]*5),('aux',[.5]*6+[2,2,0]+[1]*5)]:
        wr=ok*np.array(w)
        def support(mat):return (mat*wr[:,None]).sum(2)
        f,m,l,h=[1/(1+(D/r)**2) for r in (25,200,750,2500)]
        a=isfine[:,None]
        for j,mat in enumerate([a*(m+l)+h,a*(m+l)+eq,a*m+l+h,a*(m+l+h),a*l+h,
                          a*m+.5*(D<=750)+(D<=2500),a*m+(D<=750)+(D<=2500), a*(m+l)+2*h]):
            val=support(mat)
            clean=np.where(isfine,val,-1.e8)
            y[tag+str(j)]=selector(s,clean,0,750)
    return y
if __name__=='__main__':disp(tryit(adjust))
