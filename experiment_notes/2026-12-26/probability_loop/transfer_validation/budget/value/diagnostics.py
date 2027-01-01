from dv_replay import *
def diagnose(b):
    frozen(b)
    D,a,city,specific,street,p=b.f
    i=b.i
    U=D[i,a,:6]
    g=D[i,a,6]
    v=D[i,a,7]
    n25=(U<=25).sum(1)
    n=(U<=200).sum(1)
    x=select(b,b.orders['plan'])
    h=b.delta
    stats={}
    def add(tag,m):
        u=m&b.pool
        stats[tag]=np.r_[u.sum(),(u&x).sum(),h[u].sum(0),abs(h[u]).sum(),h[u&x].sum(0)]
    add('all',i>=0)
    add('called',x)
    add('passed',~x)
    for t,cond in [('city',city),('other',~city),('specific',specific),('noV',~specific),('local',v<=200)]:
        add(t,cond)
    for key,m in [('street',g<=25),('close',(g>25)&(g<=200)),('local',(g>200)&(g<=750)),('mid',(g>750)&(g<=1500)),('far',g>1500)]:
        for t,cond in [('city',city),('other',~city),('v',specific),('noV',~specific),('sparse',n<=2),('dense',n>=3),('tight',n25>=5),('valid',(U<1e5).all(1))]:
            add(key+'_'+t,m&cond)
    return stats

if __name__=='__main__':
    s=compare(diagnose,('123','145','245','345'))
    for k,data in s.items():
        print(k,*[list(map(int,np.r_[r[0:2],r[2:7].sum(),r[-5:].sum(),r[6]].round())) for r in data.mean(1)])
