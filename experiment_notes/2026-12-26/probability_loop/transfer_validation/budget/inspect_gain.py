from bench import *
def groups(b):
    i,D,a,v,h=b.i,b.D,b.a,b.v,b.labels
    Y=lambda j:h[i,j]
    k=b.no
    na=(D[i,a][:,C]<=200).sum(1)
    ag=D[i,a,1]
    near=(ag<=25)
    for label,mask in [('tiny',ag<=1),('tight',(ag>1)&near),('local',(ag>25)&(ag<=200)),('middle',(ag>200)&(ag<=500)),('regional',(ag>500)&(ag<=1000)),('distant',(ag>1000)&(ag<=2500)),('remote',ag>2500)]:
        m=mask&b.el&b.city
        gap=(Y(b.yes)-Y(k))[m]
        print(label,m.sum(),gap.sum(0), 'A vs stop', (Y(a)-Y(k))[m].sum(0),'Xvs paid', (Y(3)-Y(b.yes))[m].sum(0))
    paid=b.el&(D[i,b.yes,3]>1)
    for t,m in [('AX',D[i,a,3]<=500),('GX',b.city&(D[:,1,3]<=500)),('VX',v&(b.vn|b.street)&(D[:,2,3]<=500)),('CX',(D[:,3,C]<=200).sum(1)>0),('unknown',na==1)]:
        m=m&paid
        print(t,m.sum(),(Y(3)-Y(b.yes))[m].sum(0))
for ds in DS[:3]:
    print(ds);groups(read(ds))
