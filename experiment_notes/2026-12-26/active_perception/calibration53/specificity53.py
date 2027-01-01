"""Measure the precision of free coordinate answers as evidence of independence."""
from echo53 import *
from five49 import observe

def syntax(x):
    def ongrid(step,eps):
        residual=x*step
        return np.all(np.abs(residual-np.round(residual))<=eps*step,axis=-1)
    return np.select([~np.isfinite(x).all(-1),ongrid(10,1.e-6),ongrid(60,5.1e-5),
                      ongrid(100,1.e-6),ongrid(10000,1.e-6)],[-1,0,1,2,3],4)

def audit_syntax(ds):
    b=source(ds)[0];o=observe(ds)
    x=o.pts;d=geo(x[:,:,None],x[:,None])
    mode=syntax(x);gap=geo(x,o.geo)
    shared=(d<=200).sum(2)
    truth=geo(x,b.gt[:,None])
    for mask in [shared==1,(shared>=2)&(shared<=3),shared>3]:
        print(ds,[(int(k.sum()),int((100*(gap[k]<=200)).mean()) if k.any() else 0,
               round(100*(truth[k]<=200).mean(),1) if k.any() else 0)
                   for k in [mask&(mode==i) for i in range(5)]],flush=True)
if __name__=='__main__':
    for ds in sets:audit_syntax(ds)
