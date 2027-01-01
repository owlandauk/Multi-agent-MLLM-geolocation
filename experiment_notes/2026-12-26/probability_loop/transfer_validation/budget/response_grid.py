from reliability_probe import *
def masks(D,i,s,k,v,specific):
    ds=D[i,s];dk=D[i,k];dx=D[:,8]
    dsk=D[i,s,k]
    dist=ds[:,8]
    moved=(dsk>200)&(dist>200)
    valid=dx[:,8]<1e5
    def support(d,r):
        return (d[:,:3]<=r).sum(1),(d[:,3:6]<=r).sum(1)
    def votes(d,r):
        return (d[:,:6]<=r).sum(1)
    b,g,h=dx[:,0],dx[:,6],dx[:,7]
    near=np.minimum(np.minimum(dx[:,:3].min(1),g),np.where(v&specific,h,1.e6))
    q=dx[:,3:6].min(1)
    joint=np.minimum((ds[:,3:6]<=2500).sum(1),(ds[:,:3]<=2500).sum(1))
    out={}
    for r in [1,25,200,750,2500]:
        a,m=support(dx,r);u,t=support(ds,r)
        lone=(q<=r)&(near>r)
        repeat=(q>r)&(near<=r)
        weak=(m<t)&(u+t>=3)
        lost=(a+m<u+t)
        for tag,z in [('copy',repeat),('lone',lone),('lone1',lone&(m==1)),('unseen',(q>r)&(near>r)),('single',lone&(m<t)),('loneloss',lone&lost),('7loss',repeat&lost),('copyq',repeat&weak),('only',lone&(joint>0)),('seen',(b<=r)&(q>750)),('false',(b<=r)&(q>r)&(g>200)),('tight',(q<=25)&(near>r)),('loneQ',(near>750)&(q<=r)),('unsupported',(a+m==0)&lost)]:
            out[str(r)+tag]=(moved&z,s)
        for tag,z in [('more',(a+m>u+t)&(m>0)),('both',(a+m>u+t)&(m>0)&(a>0)),('reg',(a+m>u+t)&(m>=t)&(m>0)),('strong',(a+m>u+t)&(m>=2)),('joint',(a+m>u+t)&(m>0)&(near<=750)),('new',(a+m>u+t)&(m>t)),('cross',(a+m>u+t)&(m>=t)&(a>0))]:
            out['use'+str(r)+tag]=(z&(dk[:,8]>200)&valid,8)
    return out
def study(b):
    i,D=b.i,b.D
    x=pick(b,routes(*feat(b,b.v))['agreement'],b.pool,b.limit)
    s,k=b.startidx,b.endidx
    return {tag:np.r_[np.sum(m&x),(b.hit[i,j]-b.hit[i,k])[m&x].sum(0)] for tag,(m,j) in masks(D,i,s,k,b.v,b.specific).items()}
if __name__=='__main__':
    data=[[study(prepare(ds,c)) for c in COMB] for ds in [DS[1],DS[2],DS[0]]]
    for k in data[0][0]:
        z=np.array([[r[k] for r in group] for group in data]).mean(1)
        if z[0,1:].sum()>=0 and z[1,1:].sum()>=0 and z[2,1:].sum()>=0 and z[0,-1]+z[1,-1]>3:
            print(k,*[a.round(1) for a in z])
