from dep_data import *
def inspect(ds,c):
    b=base(get(ds,c)); x=old(b)['gain_inactive']
    i,D,a=b.i,b.D,b.a
    d=D[i,a]
    s=D[i,b.s]
    valid=b.v & b.specific
    g=d[:,6]
    v=d[:,7]
    near=(d[:,:6]<=200).sum(1)
    dev=b.delta
    stats={}
    def row(key,m):
        mask=m&b.pool
        stats[key]=np.r_[mask.sum(),x[mask].sum(),dev[mask].sum(0),abs(dev[mask]).sum(),dev[mask&x].sum(0)]
    row('all',i>=0)
    for k,m in [('out',~b.pool),('extra',b.allow&~b.pool),('off',~b.allow),('in',x),('pass',b.pool&~x)]:
        stats[k]=np.r_[m.sum(),x[m].sum(),dev[m].sum(0),abs(dev[m]).sum(),dev[m&x].sum(0)]
    for key,m in [('V',valid),('noV',~valid),('city',b.city),('noCity',~b.city),('tight',(d[:,:6].max(1)<=25)&(g<=25)),('precise',b.street&b.v),
                  ('names',b.s>=9),('sG',b.s==6),('sV',b.s==7),('sB',b.s<3),('sQ',(b.s>=3)&(b.s<6))]:
        row(key,m)
    for hi,lo in zip([25,200,500,750,1500,2500,1e6],[-1,25,200,500,750,1500,2500]):
        m=(g<=hi)&(g>lo)
        row('g'+str(hi),m)
        for t,z in [('c',b.city),('o',~b.city),('n',near>=4),('s',near<4),('v',valid),('u',~valid)]:row('g'+str(hi)+t,m&z)
    for j in range(1,7):row('n'+str(j),near==j)
    return stats
if __name__=='__main__':
    data=[[inspect(ds,c) for c in ('123','145','245','345')] for ds in [DS[1],DS[2],DS[0]]]
    for k in data[0][0]:
        mat=np.array([[r[k] for r in group] for group in data]).mean(1)
        if k.startswith('g') and not k[-1].isdigit():continue
        print(k,*[list(map(int,np.r_[r[:2],r[2:7],r[2:7].sum(),r[-5:].sum()].round())) for r in mat])
