from trials import *
def selector(s,score,margin=0,dist=750,base=None,only=None):
    k=s.k if base is None else base
    i,D=s.i,s.D
    best=np.where(s.ok,score,-1e9).argmax(1)
    change=(score[i,best]-score[i,k]>margin)&(D[i,best,k]>dist)
    if only is not None:change &=only
    return np.where(change,best,k)

def choices(s):
    i,D,k,a=s.i,s.D,s.k,s.a
    ok=s.ok.copy()
    ok[:,7]&=s.spec[:,7]
    tag=s.cc
    eq=(tag[:,:,None]==tag[:,None,:])&(tag[:,:,None]!=0)
    scores={}
    for weights,w in [('same',[1]*14),('split',[1]*6+[2,2,0]+[1]*5),
                     ('fav',[2]+[1]*5+[1,1,0]+[.6]*5),('aux',[.5]*6+[2,2,0]+[1]*5)]:
        w=ok*np.array(w)
        def support(mat):return (mat*w[:,None]).sum(2)
        c=support(eq)
        f,m,l,h=[support(D<=r) for r in (25,200,750,2500)]
        p,t,u=[support(1/(1+(D/r)**2)) for r in (200,750,2500)]
        z=c+.1*(p+t+u)
        for key,val in dict(country=z,combined=c+m+l+h,soft=p+t+u,reg=t+u,
                          pop=.2*f+m+l+.5*h,prod=(l+1)*(h+1),multi=c+.5*p+t+u,
                          region=l+h+.1*m,geo=(p+t+u+c)*s.spec,heavy=t+2*u).items():
            scores[weights+key]=selector(s,val,0,750)
    return scores
if __name__=='__main__':disp(tryit(choices))
