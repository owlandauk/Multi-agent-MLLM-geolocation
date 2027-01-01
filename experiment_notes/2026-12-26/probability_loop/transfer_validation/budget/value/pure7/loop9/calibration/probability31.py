from locked31 import *
from groups12 import bootstrap
def evaluate_probability(ds):
    src=cohort7(ds)
    b=scoring(ds)
    p,u,_=forecast(ds)
    p=updated(src,p)
    post=posterior31(src,geoinfo(ds).named[:,:6],p)
    with np.load(F31/ds/'arms.npz') as z:
        def mask(key):return routes(src,z['q'+key],z['n'+key])
        old,new=mask('previous'),mask('111')
        both=(old>=2)&(new>=2)&~first_wave(src)
        obsid=obs(src)[both]
        h=z['t111']
        before=b.hit[b.i,h[old,b.i]]
        after=b.hit[b.i,h[new,b.i]]
    def loss(a):
        l=a[both]
        return np.column_stack([-np.log(l[np.arange(len(l)),obsid].clip(1.e-10)),((l-np.eye(8)[obsid])**2).sum(1)])
    f,g=loss(p),loss(post)
    print(ds,'held',both.sum(),'NLL/Brier',f.mean(0).round(5),g.mean(0).round(5),
          'changes',int((old//2!=new//2).sum()),int((old%2!=new%2).sum()),int((h[old,b.i]!=h[new,b.i]).sum()),
          'net fixes',np.maximum(after-before,0).sum(0),np.minimum(after-before,0).sum(0),flush=True)
if __name__=='__main__':
    for ds in ALL:evaluate_probability(ds)
