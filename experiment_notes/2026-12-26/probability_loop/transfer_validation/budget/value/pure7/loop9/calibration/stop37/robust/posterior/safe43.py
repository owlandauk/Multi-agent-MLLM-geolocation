"""Protect broad and fine-scale mass, generate nearby spherical candidates."""
from bridge43 import *

def gates(r,q):
    xyz=np.concatenate([r.x,r.lex,r.city],1)
    old=geo(xyz,r.p[:,None]);new=geo(xyz,q[:,None])
    def lose(d):return ((new>d)&(old<=d))
    def diff(d):return ((new<=d).astype(int)-(old<=d)).sum(1)
    return dict(raw=~(lose(750)|lose(2500))[:,:14].any(1),all=~(lose(750)|lose(2500)).any(1),
        net=(diff(750)>=0)&(diff(2500)>=0),
        fine=(diff(25)>=0)&(diff(750)>=0)&(diff(2500)>=0),
        utility=(diff(25)+diff(200)>0)&(diff(750)>=0)&(diff(2500)>=0),
        none=r.i>=0)
def options(r):
    guards=protect(r)
    for endpoint,q,gap in endpoints(r):
        pt=toward(r.p,q,np.full(len(q),.5))
        active=(gap>200)&(gap<=400)
        for tag,mask in gates(r,pt).items():
            for kind in ['bare','weak','isolated','outlier','none','discord','nosnap','low']:
                yield (endpoint,tag,kind),pt,active&mask&guards[kind]

def scan_safe(ds):
    r=original(ds);old=hits(ds,r.p)
    rows={};prev=None
    for key,q,mask in options(r):
        if prev is not q:
            delta=hits(ds,q)-old
            prev=q
        rows[key]=np.r_[mask.sum(),delta[mask].sum(0)]
    return rows

if __name__=='__main__':
    data=[scan_safe(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in sorted(allz.items(),key=lambda x:x[1][:3,3].sum(),reverse=True):
        if z[:3,1:].sum(1).min()>=-4 and z[:3,3].min()>=0 and z[3,3]>=4:print(k,'m',z[:,0],'net',z[:,1:].sum(1),'200',z[:,3],'dis',z[3,1:])
