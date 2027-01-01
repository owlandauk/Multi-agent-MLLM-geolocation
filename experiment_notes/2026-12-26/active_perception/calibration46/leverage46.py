"""Post-hoc routing limits on the observed candidate bank. Never used by a planner."""
from evaluate46 import *
def leverage(ds):
    b,p=source(ds);w=plan(ds)
    routes=controls42(ds,w)[0]
    m,order=replay(b,p,w,PRICES,CAP[ds],chunk=256)
    t=outcome(ds);h=t['11'];y=h[m,b.i];oracle=t['oracle'][m,b.i]
    print(ds,'gap paid', (oracle-y).sum(0),'unconstrained routing headroom',(h.max(0)-y).sum(0))
    for k in ['myopic','one_adv','static']:
        z=routes[k] if k in routes else static(ds,w)
        diff=y-h[z,b.i]
        print(k,'changed mask',sum(z!=m),'changed hits',(diff!=0).any(1).sum(),'net',diff.sum(0),'200 potential',
              np.sum((z!=m)&(y[:,2]==0)&(h[:,b.i,2].max(0)==1)))
    for a in [1,2]:
        both=(m==3)&(order==a)
        d=y[both]-h[a,both]
        print('after',a,'double',both.sum(),'changed',np.any(d,axis=1).sum(),'net',d.sum(0),
              '200 fixes/breaks',[(d[:,2]==s).sum().item() for s in [1,-1]])
if __name__=='__main__':
    for ds in sets:leverage(ds)
