from potential32 import *
from groups12 import slice12
def simulation():
    b=cohort7('original')
    p,u,_=forecast('original')
    words=geoinfo('original').named[:,:6]
    data=list(compact32())[2]
    t,h=data[2],data[-1]
    result=[]
    for seed in [42,101,702,777,905]:
        for idx in groups(seed):
            x=slice12(b,idx)
            post=updated(x,p[idx])
            q,now,n=route22(x,post,u[idx]);simple=immediate(x,True,True)+5*first_wave(x)
            move=pilot32(x,words[idx],t[0,idx],t[2,idx])
            move=(move[:,7]-move[:,4])*(1.-selector(x,post)["agree"])
            def score(v):return h[idx,simulate(x,t[:,idx],v,n)].sum(0)
            ref=score(simple)
            result.append(np.stack([np.r_[score(q+m*move)-ref,(score(q+m*move)-score(now+m*move)).sum()] for m in [0.,.2]]))
    y=np.stack(result)
    for i in [0,1]:
        a=y[:,i,:5].sum(1);c=y[:,i,5]
        print('vs simple',sum(a>0),sum(a<0),y[:,i,:5].sum(0),'vs myopic',sum(c>0),sum(c<0),c.sum())
    print('changes by seed',np.diff(y,axis=1).reshape(5,10,6).sum(1))
if __name__=='__main__':simulation()
