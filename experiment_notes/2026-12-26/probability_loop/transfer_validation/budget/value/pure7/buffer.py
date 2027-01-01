from spatial import *
def layers(s):
    ok,fine,eq=features(s)
    i,D,a,k=s.i,s.D,s.a,s.k
    prob=prop(s)
    f,m,l,h=[1/(1+(D/r)**2) for r in (25,200,750,2500)]
    wr=ok*(1-prob)
    a1=fine[:,None]
    local=(wr[:,None]*a1*(m+l)).sum(2)
    region=(wr[:,None]*h).sum(2)
    exact=(wr[:,None]*(D<=2500)).sum(2)
    country=((D<=2500)*s.H[:,None]).max(2)
    return local,region,exact,country,fine

def testzone(s):
    i,D,a,k=s.i,s.D,s.a,s.k
    local,h,exact,country,fine=layers(s)
    y={}
    for j,f in enumerate([local+2*h+4*country,local+2*exact+4*country,
                        .5*local+2*h+exact+4*country,local+2*h+4*s.H,
                        local+2*h+2*country+2*s.H]):
        for t in (0,.5,1,2):
            mid=local+h+t*exact
            y[str(j)+'/'+str(t)]=midfar(s,np.where(fine,mid,-1.e8),np.where(fine,f,-1.e8))
        for t in [1,2]:
            c=midfar(s,np.where(fine,local+h,-1.e8),np.where(fine,f,-1.e8))
            limit=exact[i,k]-exact[i,c]
            y[str(j)+'cut'+str(t)]=np.where((D[i,k,c]<=2500)&(limit>t),k,c)
    return y
if __name__=='__main__':disp(gains(testzone))
