"""Fixed V42 routing and conservative nearby proposals on purchased replies."""
from safe43 import *

def move(r,endpoint='raw_close',gate='utility',guard='low'):
    _,q,d=next(t for t in endpoints(r) if t[0]==endpoint)
    new=toward(r.p,q,np.full(len(q),.5))
    active=(d>200)&(d<=400)&protect(r)[guard]&gates(r,new)[gate]
    return np.where(active[:,None],new,r.p)

def summary(ds):
    r=original(ds)
    b=source(ds)[0]
    old=hits(ds,r.p)
    base=load(ds)[3]
    for key in [('raw_close','utility','low'),('raw_far','utility','low'),('raw_far','utility','isolated'),('lex_far','utility','isolated')]:
        pt=move(r,*key)
        h=hits(ds,pt)
        z=bootstrap(dict(plan=h,**base),b.group,['five','eight'])
        print(ds,key[0],key[-1],(h-old).sum(0),'joint',np.mean((z>0).all((1,2))),'per',np.mean((z>0).all(1),0).round(3),flush=True)

if __name__=='__main__':
    for ds in sets:summary(ds)
