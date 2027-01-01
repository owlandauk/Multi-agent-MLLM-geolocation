from robustplan26 import *
def stress26():
    ds='original';src=cohort7(ds)
    b,s,k,t,m=current24(ds)
    raw,u,_=forecast(ds)
    data=[]
    for seed in [42,101,702,777,905]:
        for idx in groups(seed):
            x=slice12(src,idx)
            p=updated(x,raw[idx])
            q,now,n=route22(x,p,u[idx])
            simple=immediate(x,True,True)+5*first_wave(x)
            h=b.hit[idx]
            def val(score):return h[x.i,simulate(x,t[:,idx],score,n)].sum(0)
            ref=val(simple)
            d={}
            for key,full,one in [('previous',q,now),*list(mixture(x,p,u[idx],q,now,n,simple))]:
                if key not in ['previous',('margin','full'),('local','tied'),('precise','valid')]:continue
                ans=val(full)
                d[key]=np.r_[ans-ref,(ans-val(one)).sum()]
            data.append(d)
    for k in data[0]:
        y=np.stack([r[k] for r in data])
        delta=y[:,:5].sum(1)
        print(k,'simple',sum(delta>0),sum(delta<0),y[:,:5].sum(0),'lookahead',sum(y[:,5]>0),sum(y[:,5]<0),y[:,5].sum())
if __name__=='__main__':stress26()
