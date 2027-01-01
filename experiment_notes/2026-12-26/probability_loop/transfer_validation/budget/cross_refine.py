from cross_router import *
def variants(b,mode='smooth'):
    z=pick(b,score(b,mode),b.pool,b.limit)
    i,D,a,q=b.i,b.D,b.a,b.qa
    def sup(w,r=2500,side=1):
        ids=slice(3,6) if side else slice(0,3)
        return (D[i,w][:,ids]<=r).sum(1)
    w=b.idx[2*b.v,i];y=b.idx[2*b.v+z,i]
    k=np.where((D[i,w,y]>2500)&(sup(w)>sup(y)),w,y)
    out={}
    def test(name,m,j):
        out[name]=(b.hit[i,j]-b.hit[i,k])[m].sum(0)
    for r in (750,1500,2500):
        far=D[i,k,a]>r
        joint=(sup(a)>sup(k))&(sup(a)>=2)&(sup(a,2500,0)>=1)
        for tag,z1 in [('joint',joint),('ext',joint&(D[i,k,6]>750)),('geo',joint&(D[i,k,6]<=750)),('weak',joint&(sup(k)==0)),('strong',joint&(sup(a)==3)),('veto',joint&~(b.v&b.street&(D[i,k,7]<=25))),('name',joint&(D[i,k][:,9:].min(1)<=750)),('loc',joint&(sup(a,750)>=2)),('street',joint&(D[i,k,7]<=25)&b.v),('G',joint&(D[i,k,6]<1e-5)),('pre',joint&~z),('paid',joint&z),('move',joint&(y!=w)),('7',joint&(sup(a,2500,0)>=2))]:
            test(str(r)+tag,far&z1,a)
        # Cross-family validation of a remote 32B correction around the medoid
        test(str(r)+'protect',z&(D[i,w,k]>r)&(sup(w)>sup(k)),w)
        test(str(r)+'extra',z&(D[i,w,k]>r)&(sup(w)>=2)&(sup(w)>sup(k))&(sup(w,2500,0)>=1),w)
        test(str(r)+'trust',z&(D[i,w,k]>r)&(sup(w,750)>=2)&(sup(w,750)>sup(k,750)),w)
    return out
if __name__=='__main__':
    data=[[variants(load(ds,c)) for c in COMB] for ds in [DS[1],DS[0],DS[2]]]
    for k in data[0][0]:
        mat=np.array([[v[k] for v in group] for group in data])
        if mat[0,:,4].mean()>=3:print(k,*[z.mean(0).round(1) for z in mat])
