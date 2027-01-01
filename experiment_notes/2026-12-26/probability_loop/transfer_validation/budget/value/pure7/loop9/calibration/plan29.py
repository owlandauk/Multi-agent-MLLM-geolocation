from distant29 import *
def scen29():
    for ds in DEV:
        src=cohort7(ds)
        b,s,k,t,m=current24(ds)
        p,u,_=forecast(ds)
        inputs=lookup15(ds,src)
        names=geoinfo(ds).named
        yield src,names,inputs,t,updated(src,p),u,b.hit
    for b,idx,inputs,base,t,p,u in batches():
        h=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII)],1)
        yield b,geoinfo('original').named[idx],inputs,t,p,u,h
@lru_cache(maxsize=1)
def setup29():
    cases=[]
    for b,names,inputs,raw,p,u,h in scen29():
        t=raw.copy()
        for a in range(4):
            s=visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
            k=np.where(raw[a]>=14,raw[a]-14,raw[a])
            t[a]=refine(b,s,distinct28(s,k,names),inputs)
        q,now,n=route22(b,p,u)
        simple=immediate(b,True,True)+5*first_wave(b)
        words=names[:,:7].copy()
        cases.append((b,words,t,p,q,now,n,simple,h))
    return cases
def assess29(fn):
    rows=[]
    for b,words,t,p,q,now,n,simple,h in setup29():
        def val(key,price):
            return h[b.i,simulate(b,t,key,price)].sum(0)
        ref=val(simple,n);old=val(q,n)
        data={}
        for key,z,y,r in fn(b,words,p,q,now,n):
            x=val(z,r)
            data[key]=np.r_[x-ref,(x-val(y,r)).sum(),x-old]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1)
        small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int((small>0).sum()),int((small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:(stats(z[1])[0],stats(z[1])[1]-stats(z[1])[2],stats(z[1])[3]),reverse=True)[:8]:
        print(k,stats(v),v[:3,6:].sum(1),v[:3,5],v[3:,:5].sum(0))
    return scores
def text29(b,words):
    D=b.D[:,:7,:7]
    c=b.co[:,:7]
    valid=(D.diagonal(axis1=1,axis2=2)<1e5)&(words!='')
    same=(c[:,:,None]==c[:,None])&(words[:,:,None]==words[:,None])&valid[:,None]
    counts=same.sum(2)
    weight=valid/counts.clip(1)
    def mass(r):return ((D<=r)@weight[:,:,None])[:,:,0]
    def copies(r):return (((D<=r)&valid[:,None]).sum(2)-mass(r))
    i,a=b.i,b.a
    x=mass(200);y=mass(750);z=mass(2500)
    return dict(literal=counts[:,6]/7,mode=counts[i,a]/7,diverse=weight.mean(1),any=counts.max(1)/7,
                missing=1-valid.mean(1),clash=(x.max(1)-x[i,a])/7,near=x[:,6]/7,far=z[:,6]/7,
                fine=x[i,a]/7,regional=y[i,a]/7,context=z[i,a]/7,dup=copies(750)[i,a]/7,
                difference=(x[i,a]-x[:,6])/7,repeated=copies(750)[:,6]/7)
def trial(b,words,p,q,now,n):
    yield 'current',q,now,n
    for key,w in text29(b,words).items():
        for gain in [.05,-.05]:
            yield (key,gain),q+gain*w,now+gain*w,n
if __name__=='__main__':assess29(trial)
