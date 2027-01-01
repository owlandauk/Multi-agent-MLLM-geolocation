"""Paired effects of accepting or rejecting verification after observing X."""
from adv_screen import *
from adv_model import routes

def screen(b):
    i,D=b.i,b.D
    x=pick(b,routes(*feat(b,b.v))['agreement'],b.pool,b.limit)
    s,k=b.startidx,b.endidx
    ds=D[i,s];dk=D[i,k];dx=D[:,8]
    out={}
    def test(name,m,j=s):
        diff=(b.hit[i,j]-b.hit[i,k])[x&m].sum(0)
        out[name]=np.r_[np.sum(x&m),diff]
    moved=(ds[:,8]>200)&(D[i,s,k]>200)
    for r in [25,200,750,2500]:
        def support(d):
            return (d[:,:3]<=r).sum(1),(d[:,3:6]<=r).sum(1)
        a,q=support(dx);u,t=support(ds)
        same=(a>0)|(dx[:,6]<=r)|(b.v&b.specific&(dx[:,7]<=r))
        for name,z in [('echo',same&(q==0)),('echoB',(dx[:,0]<=r)&(q==0)),('echoG',(dx[:,6]<=r)&(q==0)),('onlyQ',~same&(q>0)),('joint',same&(q>0)),('novel',~same&(q==0)),('weak',q<t),('quorum',(t>=2)&(q<t)),('unsupported',(a+q==0)),('isolated',(q==0)&(t>0)&(~same)),('proB',(a>0)&(q==0)),('GandV',(dx[:,6]<=r)&b.v&(dx[:,7]<=r)),('alone',q==0)]:
            test(str(r)+name,moved&z)
        for name,z in [('both',(a>0)&(q>0)),('Q',q>0),('switch',(q>t)&(a>=1)),('weakQ',(q>=t)&(a>=1)),('more',(a+q>u+t)&(q>0)),('new',~same&(q>0)),('new2',~same&(q>=2))]:
            test('force'+str(r)+name,z&(D[i,k,8]>200)&(dx[:,8]<1e5),8)
    for r in [0,25,200,500,750,1000,1500,2000,2500]:
        test('move'+str(r),D[i,s,k]>r)
    return out
if __name__=='__main__':
    data=[[screen(prepare(ds,c)) for c in COMB] for ds in [DS[1],DS[2],DS[0]]]
    for k in data[0][0]:
        z=np.array([[r[k] for r in group] for group in data]).mean(1)
        if k.startswith('move') or (z[0,-1]>1 and z[1,-1]>1) or z[0,1:].sum()>2:
            print(k,*[a.round(1) for a in z])
