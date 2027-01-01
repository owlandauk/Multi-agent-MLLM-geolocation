from distant29 import *
def case31(ds):
    src=cohort7(ds)
    b,s,k,_,_=current24(ds); i=s.i; D=s.D
    w=geoinfo(ds).named
    k=distinct28(s,np.where(k>=14,k-14,k),w)
    valid,w,freq,rep,rarity,diff,unique=votes28(s,w)
    same=(w==w[i,k,None])&valid&(w!='')&(s.cc==s.cc[i,k,None])
    gap=D[i,k]
    exact=(same&(gap>200)).any(1)
    h=b.hit[i,refine(b,s,k,lookup15(ds,b))]
    print(ds,'spread',exact.sum(),'common',((rep[i,k]>=2)&(freq[i,k]>.05*len(i))).sum())
    for name,use in [('split',exact),('near',exact&(gap.clip(0,20001)*same).max(1).__le__(750)),('repeat',rep[i,k]>=3),('common',freq[i,k]>.1*len(i)),('rare',freq[i,k]<5)]:
        print(name,use.sum(),np.round(100*h[use].mean(0),1),'available',(use&(h[:,2]==0)&(b.hit[:,:14,2]*valid).any(1)).sum())
if __name__=='__main__':
 for ds in DEV:case31(ds)
