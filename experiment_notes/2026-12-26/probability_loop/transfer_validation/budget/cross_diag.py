from cross_base import *
def changes(b):
    i,D,a,q,k=b.i,b.D,b.a,b.qa,b.orig
    stop=b.idx[2*b.v,i];paid=b.idx[2*b.v+1,i]
    tt=b.hit[i,stop]-b.hit[i,paid]
    out={}
    def test(name,m,j=None,base=None):
        out[name]=(tt if j is None else b.hit[i,j]-b.hit[i,k if base is None else base])[m].sum(0)
    for r in [750,2500]:
        def support(x):return (D[i,x][:,b.start:6]<=r).sum(1)
        pre=support(stop);post=support(paid)
        for tag,z in [('all',i>=0),('zero',post==0),('lose',post<pre),('win',post>=pre),('indep',pre>=2),('noG',~b.city),('noV',~b.v),('G',D[i,paid,6]<=750),('A',D[i,stop,a]<=750),('q3',D[i,stop,q]<=750)]:
            use=b.x&(D[i,stop,paid]>r)&z
            test(str(r)+tag,use)
        test('q'+str(r),(D[i,k,q]>r)&(support(q)>=2)&(support(k)==0),q)
        test('a'+str(r),(D[i,k,a]>r)&(support(a)>support(k)),a)
        test('noX'+str(r),~b.x&(D[i,k,a]>r)&(support(a)>support(k)),a)
        test('stop'+str(r),b.x&(D[i,stop,paid]>r))
        for t in (1,2,3):
            test('qagree'+str(r)+str(t),(D[i,k,q]>r)&(support(q)>=t)&(D[i,q,a]<=750),a)
            test('qonly'+str(r)+str(t),(D[i,k,q]>r)&(support(q)>=t)&(D[i,q,a]>750),q)
    return out
if __name__=='__main__':
    rows=[changes(load(ds)) for ds in [DS[1],DS[0],DS[2]] if (DIR/(ds+'_cross345.npz')).exists()]
    for k in rows[0]:print(k,*(r[k].tolist() for r in rows))
