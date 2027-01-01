from stress36 import *
def rules36(b,p,base,now,q,n,signal):
    deficit=now-base
    future=q-now
    agreement=selector(b,p)['agree']
    vague=p[:,:2].sum(1)
    valid=1-vague
    move=.2*signal
    down=np.minimum(move,0)
    guard=move*(1-agreement)
    pilot=first_wave(b)
    z=obs(b)[pilot]
    city=float((z>=2).mean())
    reliable=float((z>=2).sum()>(z<2).sum())
    early=float((z==0).mean())
    from locked36 import credible36
    for key,v in [('V32',now+down),('V35',now+guard),('V36',now+guard if credible36(b) else base)]:
        yield key,v+future,v,n
def test36():
    b=cohort7('original')
    p,u,_=forecast('original')
    words=geoinfo('original').named[:,:6]
    data=list(compact32())[2]
    t,h=data[2],data[-1]
    c=np.stack([decide(visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool))) for v,n in product([False,True],repeat=2)])
    result=[]
    def evaluate(x,post,move,q,now,n,simple,heads,hits,geoheads):
        def score(v):
            m=routes(x,v,n)
            return np.stack([hits[x.i,j[m,x.i]].sum(0) for j in (heads,geoheads)])
        base=score(simple)
        values={}
        for key,z,y,_ in rules36(x,post,simple,now,q,n,move):
            val=score(z);short=score(y)
            values[key]=np.r_[val[0]-base[0],(val-short).sum(1),(val[1]-base[1]).sum()]
        return values
    main=[]
    for j,(x,move,heads,post,q,now,n,simple,hits) in enumerate(compact32()):
        if j>=3:break
        if j==2:geoheads=c
        else:
            with np.load(F32/DEV[j]/'arms.npz') as z:geoheads=z['tC11']
        main.append(evaluate(x,post,move[:,7]-move[:,4],q,now,n,simple,heads,hits,geoheads))
    for seed in [138,274,387,502,639]:
        for idx in groups(seed):
            x=slice12(b,idx)
            post=updated(x,p[idx])
            cache=neighbors32(x,words[idx])
            q,now,n=route22(x,post,u[idx])
            z,_,_=route35(x,t[:,idx],post,u[idx],cache)
            shift=(z-q)/.2
            if selector(x,post)['agree'].any():
                from potential32 import pilot32
                r=pilot32(x,words[idx],t[0,idx],t[2,idx]);shift=r[:,7]-r[:,4]
            simple=immediate(x,True,True)+5*first_wave(x)
            result.append(evaluate(x,post,shift,q,now,n,simple,t[:,idx],h[idx],c[:,idx]))
    for key in main[0]:
        v=np.stack([r[key] for r in result])
        a=v[:,:5].sum(1);m=v[:,5:]
        j=np.stack([r[key] for r in main])
        print(key, (a>0).sum(),(a<0).sum(),a.sum(),m.sum(0),j[:,:5].sum(1),j[:,5],j[:,7])
if __name__=='__main__':test36()
