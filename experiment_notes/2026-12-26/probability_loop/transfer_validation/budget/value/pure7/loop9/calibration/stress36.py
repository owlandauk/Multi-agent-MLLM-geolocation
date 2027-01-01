"""Re-estimate the observation kernel across photographer subsets, with endpoints fixed."""
from decision36 import *
from groups12 import slice12
from potential32 import compact32
def stress():
    b=cohort7('original')
    p,u,_=forecast('original')
    words=geoinfo('original').named[:,:6]
    data=list(compact32())[2]
    t,h=data[2],data[-1]
    c=np.stack([decide(visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool))) for v,n in product([False,True],repeat=2)])
    result=[]
    for seed in [42,101,702,777,905]:
        for idx in groups(seed):
            x=slice12(b,idx)
            post=updated(x,p[idx])
            cache=neighbors32(x,words[idx])
            q,now,n=route35(x,t[:,idx],post,u[idx],cache)
            q0,now0,_=route32(x,t[:,idx],post,u[idx],cache)
            simple=immediate(x,True,True)+5*first_wave(x)
            adjust=agreement36(x,t[:,idx],cache)
            def score(v,table=t):return h[idx,simulate(x,table[:,idx],v,n)].sum(0)
            base=score(simple);geo=score(simple,c)
            def stat(z,y):
                val=score(z);frozen=score(z,c)
                return np.r_[val-base,(val-score(y)).sum(),(frozen-geo).sum(),(frozen-score(y,c)).sum()]
            rows=[stat(q0,now0),stat(q,now)]
            for step in (adjust[:,14],adjust[:,17],adjust[:,6::7].mean(1)):
                rows.append(stat(q+.2*step,now+.2*step))
            result.append(np.stack(rows))
    y=np.stack(result)
    for i in range(y.shape[1]):
        a=y[:,i,:5].sum(1);m=y[:,i,5:]
        print(i, 'wins/losses',sum(a>0),sum(a<0),'hits',y[:,i,:5].sum(0),'other',m.sum(0), (m>0).sum(0),(m<0).sum(0))
    print('gain over v35 per seed',(y[:,2:,:5]-y[:,1:2,:5]).reshape(5,10,3,5).sum((1,3)))
if __name__=='__main__':stress()
