"""Fresh grouped development partitions. Terminal tables fixed, re-budget every subset."""
from robust40 import *
from groups12 import slice12
def stress40():
    b=cohort7('original')
    p,u,_=forecast('original')
    words=geoinfo('original').named[:,:6]
    t0=list(compact32())[2][2]
    gen=prepare40()
    next(gen);next(gen);_,t,_,_,_,_,_,h,_,c=next(gen)
    result=[]
    for seed in range(1200,1210):
        for idx in groups(seed):
            x=slice12(b,idx)
            post=updated(x,p[idx])
            cache=neighbors32(x,words[idx])
            q,now,n=route35(x,t0[:,idx],post,u[idx],cache)
            simple=immediate(x,True,True)+5*first_wave(x)
            def value(v):
                m=routes(x,v,n)
                return np.stack([h[idx,j[m,idx]].sum(0) for j in (t,c)])
            baseline=value(simple)
            rows={}
            for key,score,imm,_ in controls(x,post,q,now,n,simple,None):
                if key!='current' and key[0] not in ('credit','bounded','hard'):continue
                a=value(score);d=value(imm)
                rows[key]=np.r_[a[0]-baseline[0],(a-d).sum(1),(a[1]-baseline[1]).sum()]
            result.append(rows)
    for key in result[0]:
        v=np.stack([r[key] for r in result])
        a=v[:,:5].sum(1);m=v[:,5:]
        print(key, (a>0).sum(),(a<0).sum(),a.sum(),v[:,:5].sum(0),m.sum(0), (m>0).sum(0),(m<0).sum(0))
if __name__=='__main__':stress40()
