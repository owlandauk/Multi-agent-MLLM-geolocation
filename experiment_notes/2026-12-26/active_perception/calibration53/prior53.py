"""Domain update from the paid pilot, preserving the N marginal in the joint observation law."""
from echo53 import *
from marginal import controls,priors,world42,augment,adjust43,robust,PRICES,reprice
from lookahead45 import continuation

def channel(ds,pilot,method):
    b=source(ds)[0];w=world42(ds)
    mass=w.law[...,0]
    prior=mass.sum(1)[w.index[pilot]].mean(0)
    y=after_v(b,pilot)[pilot]
    a=np.bincount(y,minlength=8)
    # Eight pseudo-observations from the source distribution. Condition on
    # the actual pilot covariates to avoid treating selection as domain shift.
    observed=(a+8*prior)/(len(y)+8)
    def normalize(x):
        return x*(mass.sum(2)/x[...,0].sum(2).clip(1.e-30))[...,None,None]
    if method=='original':return w.law
    if method=='class':
        return normalize(w.law*(observed/prior.clip(1.e-20))[None,None,:,None])
    if method=='odds' or observed[0]<prior[0]:
        ratio=(observed[0]/(1-observed[0]))/(prior[0]/(1-prior[0]))
        x=w.law.copy()
        x[:,:,0]*=ratio
        return normalize(x)
    assert method=='missing'
    # Independent loss channel. No improvement or damage from a missing response.
    loss=(observed[0]-prior[0])/(1-prior[0])
    x=(1-loss)*w.law
    add=w.law.sum(2)*loss
    add[...,3]=add[...,1];add[...,4]=add[...,2]
    x[:,:,0]+=add
    return x

def adapted53(ds,seed,method,sl=True,dst=True):
    pilot=sample(ds,seed,mode='all')
    rate=estimate(ds,pilot,'lower')
    from robust42 import ablate
    b=source(ds)[0];f=controls(ds) if sl and dst else ablate(b,priors(ds)[0],sl,dst)
    confidence=max(2*rate-1,0)**2
    region=confidence*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*region
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+region[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(priors(ds)[1]*after).sum(1))-.15*f.tight
    after=np.column_stack([after-.15*f.tight[:,None],before])
    w=world42(ds);law=channel(ds,pilot,method)
    np.testing.assert_allclose(law[...,0].sum(2),w.law[...,0].sum(2),atol=1.e-12)
    chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(law[w.index[ids]],f,before,after,ids,.5,.5,.5)
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=pilot,first=merge('first'),
         p={a:law[...,0].sum(3-a)[w.index] for a in (1,2)})
    c=adjust43(ds,c)
    v=continuation(ds)[1]
    c.tables.later[1]+=.05*confidence*(v-(c.p[1]*v).sum(1,keepdims=True))
    out=reprice(c,np.zeros(2))
    out.p=c.p;out.first=c.first
    return out

def study53(ds,seeds=range(1200,1204)):
    b=source(ds)[0];t=table50(ds)[0];result={}
    for seed in seeds:
        w=inputs48(ds,seed)
        ref=allocate(ds,w)['plan']
        paid=(ref>=2)&~w.pilot
        y=np.eye(8)[after_v(b,paid)[paid]]
        def brier(p):return ((p[paid]-y)**2).sum(1).mean()
        for method in ('original','class','odds','missing'):
            c=adapted53(ds,seed,method)
            if method=='original':
                np.testing.assert_allclose(c.tables.two,w.tables.two)
                np.testing.assert_allclose(c.tables.later[1],w.tables.later[1])
            r=allocate(ds,c)
            m=r['plan']
            h=t[m,b.i]
            result.setdefault(method,[]).append(np.r_[brier(c.p[2])*100,(m!=ref).sum(),(m==3).sum(),
                (h-t[ref,b.i]).sum(0),[(h-t[r[j],b.i]).sum() for j in ('myopic','adv','static','fixed')]])
    for method,v in result.items():print(ds,method,np.mean(v,0).round(2).tolist(),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or sets:study53(ds)
