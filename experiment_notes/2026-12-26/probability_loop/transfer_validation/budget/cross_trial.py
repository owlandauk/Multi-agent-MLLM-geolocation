from cross_base import *
def vote(D,q,r):
    return (D[:,q]<=r).sum(1)
def explore(b):
    i,D,a,q=b.i,b.D,b.a,b.qa
    s=b.idx[2*b.v,i];k=b.idx[2*b.v+1,i]
    def sup(w,r=2500,side=1):
        ids=slice(b.start,6) if side else slice(0,b.start)
        return (D[i,w][:,ids]<=r).sum(1)
    w=np.where(b.x&~((D[i,s,k]>2500)&(sup(s)>sup(k))),k,s)
    out={}
    def test(name,m,j):
        out[name]=(b.hit[i,j]-b.hit[i,w])[m].sum(0)
    for r in [750,1500,2500]:
        mis=D[i,w,q]>r
        for tag,j in [('a',a),('q',q),('s',s)]:
            remote=D[i,w,j]>r
            for key,guard in [('loss',sup(w)<sup(j)),('all',sup(j)==3),('2',sup(j,750)>=2),('tight',sup(j,750)==3),('vote',(sup(j,750)>sup(w,750))&(sup(j,750)>=2)),('joint',(sup(j)>=2)&(sup(j,2500,0)>0)&(sup(w)<sup(j)))]:
                test(str(r)+tag+key,remote&guard,j)
        for tag,z in [('g',D[i,w,6]<1e-6),('street',b.v&b.street&(D[i,w,7]<1e-6)),('cons',D[i,w][:,9:].min(1)<1e-6),('x',b.x&(w!=s)),('stop',~b.x),('nearA',D[i,q,a]<=750),('farA',D[i,q,a]>750)]:
            test(str(r)+tag+'Q',z&mis&(sup(q,750)>=2),q)
            test(str(r)+tag+'A',z&(D[i,w,a]>r)&(sup(a)>sup(w)),a)
    return out
if __name__=='__main__':
    ans=[explore(load(DS[1],c)) for c in COMB]
    for k in ans[0]:
        mat=np.array([v[k] for v in ans])
        if mat.mean(0)[-1]>=3:print(k,mat.mean(0).round(1),mat[:,4].min())
