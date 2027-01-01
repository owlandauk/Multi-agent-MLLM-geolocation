from headroom25 import *
from duplicate17 import bygroup
def policy(ds):
    b,s,k,t,m=current24(ds)
    x=b.i
    old=b.hit[x,k]
    out={}
    for action in (1,2):
        j=t[m&~action,x]
        a=np.where(k>=14,k-14,k)
        c=np.where(j>=14,j-14,j)
        gap=s.D[x,a,c]
        gain=b.hit[x,j]-old
        for key,yes in [('direct',a<6),('g',a==6),('v',a==7),('name',a>=9)]:
            for label,valid in [('base',c<6),('G',c==6),('V',c==7),('name',c>=9)]:
                for scale,condition in [(25,gap<=200),(200,(gap>200)&(gap<=2500)),(2500,gap>2500)]:
                    use=condition&valid&yes&((m&action)>0)
                    out[action,label,key,scale]=np.r_[use.sum(),gain[use].sum(0)]
    return out
if __name__=='__main__':
    y=[policy(ds) for ds in DEV]
    for key in y[0]:
        a=np.stack([d[key] for d in y])
        if a[-1,0]>40 and a[:,1:].sum(1).max()>=0:print(key,a[:2,1:].sum(1),a[-1])
