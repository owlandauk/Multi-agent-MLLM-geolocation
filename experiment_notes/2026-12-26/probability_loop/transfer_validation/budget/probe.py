from budget_compare import *
def changes(b):
    h=b.labels
    i,D,a,v=b.i,b.D,b.a,b.v
    s,idx=build(b,'mixed','support')
    x=select(b,np.where(v,s[:,1],s[:,0]),.6)
    k=idx[i,v*2+x]
    out={}
    def test(name,m,j):
        out[name]=(h[i,j]-h[i,k])[m].sum(0)
    na=(D[i,a][:,C]<=200).sum(1)
    ag=D[i,a,1]
    near=(ag<=25)&b.city
    for r in [1,25,100,200]:
        ng=(D[:,1,C]<=r).sum(1)
        nv=(D[:,2,C]<=r).sum(1)
        nk=(D[i,k][:,C]<=r).sum(1)
        nc=(D[i,a][:,C]<=r).sum(1)
        nx=(D[:,3,C]<=r).sum(1)
        z=(k==2)&(nv==0)&(D[i,a,2]>25)
        test('vG'+str(r),z&near,1)
        test('vA'+str(r),z&(nc>=3),a)
        test('vX'+str(r),z&x&(nx>=2),3)
        test('vG_far'+str(r),z&b.city&(ng>=2),1)
        test('xG'+str(r),x&(k==3)&b.city&(ng>nk)&(D[:,1,3]<=200),1)
        test('xA'+str(r),x&(k==3)&(nc>nk)&(D[i,a,3]<=200)&(D[i,a,3]>25),a)
        test('gA'+str(r),(k==1)&(nc>nk)&(ag>25)&(ag<=200),a)
        test('vplus'+str(r),v&b.street&(k!=2)&(nv>=2)&(D[i,k,2]<750),2)
        test('vnext'+str(r),v&b.street&(k!=2)&(nv>nk)&(D[i,k,2]<750),2)
        test('local'+str(r),(k==a)&b.city&(ng>nk)&(ag<=750),1)
        test('supp'+str(r),x&(k==a)&(nx>=nk)&(nx>=1)&(D[i,a,3]>200)&(D[i,a,3]<=2500),3)
    return out
if __name__=='__main__':
    ss=[changes(read(ds)) for ds in DS[:3]]
    for key in ss[0]:
        if sum(s[key].sum() for s in ss)>=1:print(key,*[s[key].tolist() for s in ss])
