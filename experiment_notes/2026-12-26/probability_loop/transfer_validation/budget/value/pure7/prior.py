from coarse import *

def prop(s):
    # All direct requests occurred before either optional purchase.
    h=np.bincount(s.cc[:,:7].ravel(),minlength=int(s.cc.max())+1).astype(float)
    h[0]=0
    return h[s.cc]/max(h.sum(),1)

def distrib(s):
    ok,fine,eq=features(s)
    i,D,a,k=s.i,s.D,s.a,s.k
    prob=prop(s)
    m,l,h=[1/(1+(D/r)**2) for r in (200,750,2500)]
    y={}
    for tag,w in [('same',[1]*14),('split',[1]*6+[2,2,0]+[1]*5)]:
        w=ok*np.array(w)
        for coeff in [.5,1,1.5,2]:
            wr=w*((1-prob)**coeff)
            for j,mat in enumerate([fine[:,None]*(m+l)+h,m+l+h,fine[:,None]*(m+l)+2*h,
                                    fine[:,None]*m+.5*(D<=750)+(D<=2500),fine[:,None]*m+l+h]):
                val=(mat*wr[:,None]).sum(2)
                if j!=1:val=np.where(fine,val,-1.e8)
                for r in (750,2500):
                    y[tag+str(coeff)+'_'+str(j)+'/'+str(r)]=selector(s,val,0,r)
    return y
if __name__=='__main__':
    y=tryit(distrib)
    for k,d in y.items():
        if (d[:,2:].min(0)>=0).all() or k in ['same1_0/750','same2_0/750','same1_1/750','same2_1/750','same1_4/750']:disp({k:d})
