"""Post-hoc count of missed and harmful corrections. Never returned to the policy."""
from stress42 import *
def inspect(ds):
    c=primary(ds)
    a,o=controls42(ds,c)
    y=score(ds,a)
    b,t,h,ref=load(ds)
    m=a['plan']
    all_fail=~(h>0).any(0)
    print(ds,'fixed misses vs 8B',((y['eight']>0)&all_fail).sum(0),'all misses vs 8B',((y['eight']>0)&(y['plan']==0)).sum(0))
    print('fix/break vs stop',(y['plan']>h[0]).sum(0),(y['plan']<h[0]).sum(0),'both',sum(m==3))
    print('vs matched changed',sum(m!=a['one_adv']),'new hits',(y['plan']>y['one_adv']).sum(0),'loss',(y['plan']<y['one_adv']).sum(0))
    both=m==3
    diff=(y['plan']-h[o,b.i])[both]
    print('second benefit',(diff>0).sum(0),'harm',(diff<0).sum(0),'flat',sum((diff==0).all(1)))
    np.testing.assert_array_equal(y['plan'].sum(0),dict(zip(sets,[[347,1098,1555,2100,2510],[280,860,1470,2440,3249],[1478,4652,7692,12017,15673],[104,350,571,907,1197]]))[ds])
if __name__=='__main__':
    for ds in sets:inspect(ds)
