from neighborhood import *
from duplicate17 import bygroup
def study(ds):
    b,s,k=input21(ds)
    names=np.where(s.ok,geoinfo(ds).named,'')
    i,D,a=s.i,s.D,s.a
    x=lookup15(ds,b);h=scoring(ds).hit
    old=h[i,refine(b,s,k,x)]
    ok=layers(s)[4]
    pair=(names[i,k,None]==names[:,:6])&(names[:,:6]!='')
    d=D[i,k,:6]
    out={}
    for mode,cand in [('center',np.where(pair,D[i,a,:6],np.inf).argmin(1)),('near',np.where(pair,d,np.inf).argmin(1)),('first',pair.argmax(1))]:
        for tag,src in [('g',k==6),('direct',k<6),('v',k==7)]:
            j=cand
            gap=D[i,k,j]
            diff=b.hit[i,j]-old
            for label,valid in [('any',i>=0),('no',~s.spec[:,7]),('uncertain',(~s.spec[:,7])|(D[i,k,7]>200)),('multi',pair.sum(1)>1),('agree',(D[i,j,:6]<=200).sum(1)>=2),('weak',(pair&(d<=25)).sum(1)==0)]:
                for chunk,mask in [('mid',gap>200),('near',(gap<=200)&(gap>25))]:
                    use=mask&pair.any(1)&src&valid
                    out[mode,tag,label,chunk]=bygroup(ds,diff*use[:,None])
    return out
if __name__=='__main__':
    data=[study(ds) for ds in DEV]
    for k in data[0]:
        a=np.vstack([d[k].sum(0) for d in data])
        if (a[:,2].min()>=0 and a[-1,2]>7) or (k[0]=='center' and k[2]=='any'):print(k,a.ravel())
