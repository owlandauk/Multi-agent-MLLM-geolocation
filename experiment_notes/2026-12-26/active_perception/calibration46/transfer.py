"""Calibrate the observation law from paid V observations on likely query targets."""
from marginal import *
from v37_data import take
from pilot43 import alias
from transfer42 import adjust
from scipy.special import expit,logit
from outcome46 import outcome

def shift(logp,goal):
    low,high=-30.,30.
    for _ in range(36):
        mid=(low+high)*.5
        if expit(logp+mid).mean()<goal:low=mid
        else:high=mid
    return .5*(low+high)

def tilted(ds,paid,alpha):
    # Preserve P(N) and each conditional distribution within the informative
    # and failed address sets. Reweight expected utility with the same factor.
    w=world42(ds)
    mass=w.law[...,0]
    pn=mass.sum(2)
    good=mass[:,:,1:].sum(2)/pn.clip(1.e-15)
    target=estimate(ds,paid,'mean')
    baseline=logit(good.clip(1.e-10,1-1.e-10))
    mix=np.bincount(w.index[paid],minlength=len(pn))[:,None]*pn/paid.sum()
    lo,hi=-30.,30.
    for _ in range(35):
        mid=(lo+hi)*.5
        if np.sum(expit(baseline+mid)*mix)<target:lo=mid
        else:hi=mid
    factor=np.exp(.5*(lo+hi)*alpha)
    mult=np.ones_like(mass)
    mult[:,:,1:]=factor
    mult*=pn[:,:,None]/(mass*mult).sum(2,keepdims=True).clip(1.e-30)
    law=w.law*mult[:,:,:,None]
    np.testing.assert_allclose(law[...,0].sum(2),pn,atol=1.e-10)
    if alpha==1.:
        assert abs(law[...,0].sum(1)[w.index[paid],1:].sum()/paid.sum()-target)<1.e-6
    return NS(law=law,index=w.index)

def adjust_both(ds,c,w):
    # Same utility supplement as V43, with the updated observation law.
    b=source(ds)[0]
    from spatial_world import initial
    f=alias(initial(b))['swing']/2
    c=adjust(c,.01*f,[1],'N')
    c=adjust(c,-.005*f,[2],'V')
    delta=-.005*f[:,None]*np.array([-1.,-1.,-1.,-.5,.5,.5,1.,0.])
    c.tables.later[1]+=delta
    joint=w.law[...,0]
    posterior=joint/joint.sum(1,keepdims=True).clip(1.e-12)
    c.tables.later[2]+=np.einsum('ijk,ij->ik',posterior[w.index],delta)
    return c

def transfer(ds,seed=None,alpha=1.,frac=.025,kind='lower',mode='all',method='plain'):
    b=source(ds)[0];f=controls(ds)
    paid=sample(ds,seed,frac,mode)
    rate=estimate(ds,paid,kind)
    w=tilted(ds,paid,alpha)
    pv=w.law[...,0].sum(1)[w.index]
    # Keep terminal prior separate from the change in conditional probabilities.
    region=max(2*rate-1,0)**2*(f.p[:,3:].sum(1)+.25)*f.n0.clip(0,1)
    before=f.local+.25*region
    after=f.local[:,None]*[.25,.25,.5,.75,.75,.75,1]+region[:,None]*[0,.25,.5,.5,.75,1,1.5]
    after=before[:,None]+(after-before[:,None])*(1-f.near+.1)[:,None]
    before=.5*(before+(priors(ds)[1]*after).sum(1))-.15*f.tight
    after=np.column_stack([after-.15*f.tight[:,None],before])
    chunks=[]
    for j in range(0,len(b.i),1024):
        ids=b.i[j:j+1024]
        table=augment(w.law[w.index[ids]],f,before,after,ids,.5,.5,.5)
        chunks.append(robust(table,PRICES,.1,.5,.5))
    def merge(k):return {a:np.vstack([getattr(g,k)[a] for g in chunks]) for a in (1,2)}
    s=NS(one=np.vstack([g.one for g in chunks]),later=merge('later'))
    c=NS(tables=s,index=b.i,events='reply',pilot=paid,first=merge('first'),
         p={a:w.law[...,0].sum(3-a)[w.index] for a in (1,2)})
    c=adjust_both(ds,c,w)
    if method=='plain':return reprice(c,np.zeros(2))
    if method=='center':return policy(ds,c,direction=1,center=True)
    if method=='later':return policy(ds,c,direction=1)
    raise KeyError(method)

def test():
    for ds in ('disjoint','im2gps3k','yfcc4k','complete'):
        b=source(ds)[0];tab=outcome(ds)
        m,_=freeze(ds);base=tab['11'][m,b.i]
        for a in (0.,.5,1.):
            c=transfer(ds,None,alpha=a)
            plan=solve(ds,c)
            if a==0:np.testing.assert_array_equal(plan,solve(ds,planner(ds,mode='all',kind='lower')))
            my=replay(b,source(ds)[1],c,PRICES,CAP[ds],depth=1,chunk=256)[0]
            print(ds,a,'vs fixed',(tab['11'][plan,b.i]-base).sum(0),'vs myopic',
                  (tab['11'][plan,b.i]-tab['11'][my,b.i]).sum(0),flush=True)
if __name__=='__main__':test()
