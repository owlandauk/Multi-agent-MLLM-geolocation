from batches26 import *
from headroom25 import current24
def envs():
    for ds in DEV:
        src=cohort7(ds)
        b,s,k,t,m=current24(ds)
        p,u,_=forecast(ds)
        yield src,t,updated(src,p),u,b.hit
    for b,idx,inputs,base,t,p,u in batches():
        h=np.concatenate([b.hit,(geo(inputs[1][:,:6],b.gt[:,None])[:,:,None]<=RADII)],1)
        yield b,t,p,u,h
def controls(b,p,u,q,now,n,simple):
    yield 'current',q,now
    # Reliability of the pilot under shift estimated by how often it can
    # return a specific location and how much the outcome is predictable.
    c=(~b.spec[first_wave(b),7]).mean()
    city=p[:,2:].sum(1)
    conc=(p*p).sum(1)
    evidence=1.-p[:,0]
    for key,w in [('flat',.5),('bank',1.-c),('valid',evidence),('city',city),
                  ('conc',conc),('entropy',1.-conc),('full',1.),('small',.25)]:
        base=simple+w*(now-simple)
        for tag,z in [('tied',w),('keep',1.),('none',0.)]:
            if tag=='none':yield (key,tag),simple+w*(q-now),simple
            else:yield (key,tag),base+z*(q-now),base
def investigate(fn):
    rows=[]
    for b,t,p,u,h in envs():
        q,now,n=route22(b,p,u)
        simple=immediate(b,True,True)+5*first_wave(b)
        def val(key):return h[b.i,simulate(b,t,key,n)].sum(0)
        ref=val(simple)
        data={}
        for key,z,y in fn(b,p,u,q,now,n,simple):
            x=val(z)
            data[key]=np.r_[x-ref,(x-val(y)).sum()]
        rows.append(data)
    scores={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    def stats(x):
        main=x[:3,:5].sum(1)
        small=x[3:,:5].sum(1)
        return (int(min(main.min(),x[:3,5].min())>0),int((small>0).sum()),int((small<0).sum()),int(small.sum()),int((x[3:,5]>0).sum()))
    for k,v in sorted(scores.items(),key=lambda z:(stats(z[1])[0],stats(z[1])[1]-stats(z[1])[2],stats(z[1])[3]),reverse=True)[:8]:
        print(k,stats(v),v[:3,:5].sum(1),v[:3,5],v[3:,:5].sum(0))
    return scores
if __name__=='__main__':investigate(controls)
