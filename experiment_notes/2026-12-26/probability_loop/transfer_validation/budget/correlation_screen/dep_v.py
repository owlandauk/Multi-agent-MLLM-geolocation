from dep_route import *
def stage(b):
    h=b.hit;i=b.i
    where=terminal(b,False,False)
    stop=terminal(b,True,False)
    delta=h[i,stop]-h[i,where]
    d=b.D[i,b.a]
    g=d[:,6]
    out={}
    def add(name,m):
        out[name]=np.r_[m.sum(),(m&~b.v).sum(),delta[m].sum(0),abs(delta[m]).sum(),delta[m&~b.v].sum(0)]
    add('all',i>=0)
    add('skip',~b.v)
    for j in range(7):
        add('n'+str(j),(d[:,:6]<=200).sum(1)==j)
    for rad in [1,25,200,750,2500]:
        add('same'+str(rad),d[:,:6].max(1)<=rad)
    for k,m in [('city',b.city),('no',~b.city),('both',(d[:,:3]<=200).any(1)&(d[:,3:6]<=200).any(1)),('7only',(d[:,:3]<=200).any(1)&~(d[:,3:6]<=200).any(1)),('3only',~(d[:,:3]<=200).any(1)&(d[:,3:6]<=200).any(1))]:
        add(k,m)
    for hi,lo in zip([25,200,500,750,1500,2500,1e6],[-1,25,200,500,750,1500,2500]):
        m=(g<=hi)&(g>lo)
        add('g'+str(hi),m)
    return out
if __name__=='__main__':
    s=compare(stage)
    for k,z in s.items():
        print(k,*[list(map(int,np.r_[r[:2],r[2:7].sum(),r[6],r[-5:].sum()].round())) for r in z.mean(1)])
