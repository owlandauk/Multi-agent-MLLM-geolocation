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
    choices={
        'V32':(now+down,1.),'V35':(now+guard,1.),
        'coarse':(now+vague*down,1.),'transfer':(now+vague*move,1.),
        'clip':(base+np.maximum(0,deficit+down),1.),
        'damp':(now+np.maximum(down,-np.abs(future)),1.),
        'up':(now+np.maximum(0,move),1.),
        'option':(base,1.), 'risk':(base+down,1.),
        'prior':(now,1.),'half':(base+.5*(deficit+down),1.),
        'variable':(base+valid*deficit+down,1.),
        'adjusted':(base+valid*(deficit+down),valid),
        'credit':(now+down,1+vague),'coefficient':(now+down,1+valid),
        'double':(now+down,2.),'weak':(now+down,.5),
        'reserve':(now+down,1-p[:,2]),'efficient':(now+down,valid),
        'validation':(now+down,1.-valid**2)}
    for key,(a,w) in choices.items():yield key,a+w*future,a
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
        for key,z,y in rules36(x,post,simple,now,q,n,move):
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
    for seed in [42,101,702,777,905]:
        for idx in groups(seed):
            x=slice12(b,idx)
            post=updated(x,p[idx])
            cache=neighbors32(x,words[idx])
            q,now,n=route22(x,post,u[idx])
            z,_,_=route35(x,t[:,idx],post,u[idx],cache)
            shift=(z-q)/.2
            assert not selector(x,post)['agree'].any()
            simple=immediate(x,True,True)+5*first_wave(x)
            result.append(evaluate(x,post,shift,q,now,n,simple,t[:,idx],h[idx],c[:,idx]))
    for key in main[0]:
        v=np.stack([r[key] for r in result])
        a=v[:,:5].sum(1);m=v[:,5:]
        j=np.stack([r[key] for r in main])
        print(key, (a>0).sum(),(a<0).sum(),a.sum(),m.sum(0),j[:,:5].sum(1),j[:,5],j[:,7])
if __name__=='__main__':test36()
