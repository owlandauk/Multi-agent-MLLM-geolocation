from budget_compare import *
def groups(b):
    i,D,a,v,h=b.i,b.D,b.a,b.v,b.labels
    s,idx=build(b,'rule')
    delta=h[i,idx[i,v*2+1]]-h[i,idx[i,v*2]]
    d=D[i,a][:,C]
    n=(d<=200).sum(1)
    ng=(d<=25).sum(1)
    ag=D[i,a,1]
    sel=select(b,np.where(b.x,np.where(v,s[:,1],s[:,0]),-np.inf),.4)
    for name,m in [('nc',~b.city),('city',b.city&(ag>200)),('local',b.city&(ag<=200))]:
        for label,z in [('one',n<=1),('two',n==2),('three',n==3),('4-5',(n>=4)&(n<=5)),('6',n==6)]:
            use=b.x&m&z
            print(name,label,use.sum(),sel[use].sum(),delta[use].sum(0))
    for name,m in [('nc',~b.city),('city',b.city&(ag>200))]:
        for label,z in [('noV',~v),('noVcity',v&~b.vn&~b.street),('Vagree',v&(b.vn|b.street)&(D[:,1,2]<=750)),('Vfar',v&(b.vn|b.street)&(D[:,1,2]>750)),('near',ag<=1000),('distant',(ag>1000)&(ag<=2500)),('far',ag>2500)]:
            use=b.x&m&z
            print(name,label,use.sum(),sel[use].sum(),delta[use].sum(0))
if __name__=='__main__':
    for ds in DS[:3]:
        print(ds);groups(read(ds))
