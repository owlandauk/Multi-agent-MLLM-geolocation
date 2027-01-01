from cross_base import *
from cross_final import information,protect

def decisions(b,kind='both'):
    i,D,a=b.i,b.D,b.a
    def support(j):return (D[i,j][:,3:6]<=2500).sum(1)
    idx=b.idx.copy()
    for j in (0,1,2,3):
        s,k=b.idx[j//2*2],b.idx[j]
        keep,anchor=protect(D[i,s,a],D[i,s,k],D[i,a,k],support(s),support(k),support(a),(D[i,a][:,:3]<=2500).sum(1),kind)
        idx[j]=np.where(anchor,a,np.where(keep,s,k))
    return idx
def scores(b,mode='cross'):
    if mode in ('rule','sensor','prior'):return getattr(b,mode)
    i,D,a=b.i,b.D,b.a
    return np.column_stack([information(D[i,a][:,:6],D[i,a,6],b.city,D[:,6,:6],b.prior[:,j],mode) for j in (0,1)])
def report(ds):
    runs=[]
    for c in COMB:
        b=load(ds,c)
        res={}
        for mode in ('cross','rule','sensor','blind','flat','swap'):
            x=pick(b,scores(b,mode),b.pool,b.limit)
            for kind in (['both','guard','old'] if mode in ('cross','sensor') else ['both']):
                h=b.hit[b.i,decisions(b,kind)[b.v*2+x,b.i]]
                res[mode+kind]=(h-b.med).sum(0)
        runs.append(res)
    for k in runs[0]:
        mat=np.array([v[k] for v in runs])
        delta=mat-np.array([v['ruleboth'] for v in runs])
        print(ds,k,'coarse',mat[:,4].min(),round(mat[:,4].mean(),1),'wins',(delta.sum(1)>0).sum(),'diff',delta.mean(0).round(1))
if __name__=='__main__':
    for ds in DS[:3]:report(ds)
