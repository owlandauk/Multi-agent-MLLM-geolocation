from adv_compare import *
from reliability import accept32
def revised(b,mode='joint'):
    i,D=b.i,b.D
    idx=decisions(b)
    if mode!='none':
        for j in (0,2):
            s,k=idx[j],idx[j+1]
            code=accept32(D[i,s],D[i,k],D[:,8],D[i,s,k],bool(j)&b.specific,mode)
            idx[j+1]=np.where(code>0,8,np.where(code<0,s,k))
    return idx
def probe(ds,c):
    b=prepare(ds,c)
    x=pick(b,routes(*feat(b,b.v))['agreement'],b.pool,b.limit)
    def total(j):return (b.hit[b.i,j[2*b.v+x,b.i]]-b.med).sum(0)
    return {m:total(revised(b,m)) for m in ['none','positive','negative','strict','lone','joint','loss','strong','regional','regional_loss','regional_consensus','multiscale']}
if __name__=='__main__':
    data=[[probe(ds,c) for c in COMB] for ds in [DS[1],DS[2],DS[0]]]
    for k in data[0][0]:
        mat=np.array([[r[k] for r in group] for group in data])
        delta=np.array([[r[k]-r['none'] for r in group] for group in data])
        print(k,mat[0,:,4].min(),delta.sum(2).mean(1).round(1),delta.mean(1)[:,4].round(1),delta.mean(1)[1].round(1))
