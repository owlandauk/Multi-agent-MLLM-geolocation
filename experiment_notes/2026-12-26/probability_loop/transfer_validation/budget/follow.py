from budget_compare import *
def propose(b):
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
    for j in [a,0,1,2,3]:
        ok=True if type(j)!=int else (v&b.street if j==2 else x if j==3 else b.city if j==1 else True)
        for tag,z in [('g', (k==1)&(D[i,1,j]<=25)),('a',(k==a)&(D[i,a,j]<=25)),('x',x&(k==3)&(D[i,3,j]<=25)),('v',v&(k==2)&(D[i,2,j]<=25))]:
            if isinstance(j,int) and 'bgvx'[j]==tag:continue
            test(tag+('a' if type(j)!=int else 'bgvx'[j]),ok&z,j)
    # Substitution of greedy for unverified city anchor
    for t,m in [('tight',near&(na>=4)),('near',near&(na<=3)),('reg',b.city&(ag>200)),('local',b.city&(ag>25)&(ag<=200)),('nog',~b.city)]:
        for zz,r in [('close',25),('far',200)]:
            test(t+zz,m&~x&b.el&(D[i,k,0]<=r),0)
    for r in [25,200,750]:
        nx=(D[:,3,C]<=r).sum(1)
        nk=(D[i,k][:,C]<=r).sum(1)
        ng=(D[:,1,C]<=r).sum(1)
        test('g'+str(r),b.city&(k==a)&(ng>nk)&(D[i,k,1]<=2500),1)
        test('avoid'+str(r),x&(k==3)&(nx==0)&(D[i,3,a]>r),b.no)
        test('promote'+str(r),x&(k==a)&(nx>nk)&(D[i,k,3]<=2500),3)
        mask=v&b.street&(D[i,k,2]>200)
        test('sG'+str(r),mask&b.city&(D[:,1,2]<=r),2)
        test('sX'+str(r),mask&x&(D[:,2,3]<=r),2)
        test('sB'+str(r),mask&(D[:,0,2]<=r),2)
    return out
if __name__=='__main__':
    ss=[propose(read(ds)) for ds in DS[:3]]
    for key in ss[0]:print(key,*[s[key].tolist() for s in ss])
