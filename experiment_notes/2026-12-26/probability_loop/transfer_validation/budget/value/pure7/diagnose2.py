from trials import *
def detail(b):
 s=observe(b); i,a,D,k=s.i,s.a,s.D,s.k
 da=D[i,a]
 near=(da[:,:6]<=750).sum(1)
 g=da[:,6]
 ag=(g>2000)
 out={}
 def add(tag,m):
    out[tag]=np.r_[m.sum(),(b.ref-b.med)[m].sum(0)[2:],(b.ref-b.seven)[m].sum(0)[2:]]
 for lo,hi in zip([0,25,200,500,1250,2000,2500,5000],[25,200,500,1250,2000,2500,5000,1e6]):
    add('g'+str(lo),(g>=lo)&(g<hi))
 for j in range(1,7):add('a'+str(j),near==j)
 for n in [True,False]:
    for v in [True,False]:
        for f in [True,False]:
            add('%d%d%d'%(n,v,f),(s.n==n)&(s.spec[:,7]==v)&(s.city==f))
 return out

if __name__=='__main__':
 d=[detail(read(ds)) for ds in DEV]
 for k in d[0]:print(k, *[' '.join(map(str,row[k]))+' |' for row in d])
