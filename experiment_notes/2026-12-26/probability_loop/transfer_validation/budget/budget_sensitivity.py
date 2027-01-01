from budget_compare import *
from scipy.special import ndtr
def norm(b,h):
    delta=h-b.ref
    _,g=np.unique(b.group,return_inverse=True)
    t=np.zeros((g.max()+1,5),int)
    np.add.at(t,g,delta)
    z=delta.sum(0)/np.maximum(1,np.linalg.norm(t,axis=0))
    return ndtr(z).prod(),np.argmin(z)
def screen(b):
    ans={}
    D,i,a=b.D,b.i,b.a
    d=D[i,a][:,C]
    ag=D[i,a,1]
    na=(d<=200).sum(1)
    ng=(d<=25).sum(1)
    nc=(d<=1).sum(1)
    prior=np.where(b.v,b.x1,b.x0)-4*b.city
    s,idx=build(b,'mixed','support')
    main=np.where(b.v,s[:,1],s[:,0])
    def test(name,score,p=.6):
        x=select(b,score,p)
        h=b.labels[i,idx[i,b.v*2+x]]
        prob,lim=norm(b,h)
        ans[name]=(np.round(prob*100,1).item(),lim.item(),summary(b,h)[0].tolist())
    for p in [.5,.55,.6,.65,.7,.75,.8]:
        test(str(p),main,p)
    for r,nn in zip([1,25,200],[nc,ng,na]):
        for n in [2,3,4,5,6]:
            s2=np.where(b.city&(ag<=25),.2*(nn>=n)+.01*prior,main)
            test(f'{r}_{n}',s2)
    for m,z in [('ag1',ag<=1),('ag25',ag<=25),('ag200',ag<=200),('loose',na<=2),('tight',na>=4),('xx',nc==1),('nc',~b.city),('noV',~b.v),('V',b.v&b.street)]:
        test('up'+m,main+.1*z)
        test('dn'+m,main-.1*z)
    return ans
if __name__=='__main__':
    ss=[screen(read(ds)) for ds in DS]
    for key in ss[0]:
        rows=[s[key] for s in ss]
        print(key,' '.join(str(int(r[0]))+'/'+str(r[2][2]) for r in rows),rows[0][2],rows[1][2])
