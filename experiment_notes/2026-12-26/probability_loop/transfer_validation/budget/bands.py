from bench import *
def inspect(b):
    i,D,a,v,h=b.i,b.D,b.a,b.v,b.labels
    Y=lambda j:h[i,j]
    k=b.no
    na=(D[i,a][:,C]<=200).sum(1)
    ag=D[i,a,1]
    near=(ag<=25)&b.city
    gap=Y(b.yes)-Y(k)
    for t,m in [('near',near),('remote',b.city&(ag>1000)),('distant',b.city&(ag>200)&(ag<=1000)),('local',b.city&(ag>25)&(ag<=200)),('no',~b.city)]:
        for j in [na<=1,(na>=2)&(na<=3),(na>=4)&(na<=5),na==6]:
            z=b.el&m&j
            print(t,z.sum(),gap[z].sum(0),'B', (Y(0)-Y(k))[z].sum(0))
    for j in [D[i,a,3]<=1,(D[i,a,3]>1)&(D[i,a,3]<=25),(D[i,a,3]>25)&(D[i,a,3]<=200),D[i,a,3]>200]:
        z=b.el&near&j
        print('nearX',z.sum(),gap[z].sum(0))
inspect(read(DS[2]))
