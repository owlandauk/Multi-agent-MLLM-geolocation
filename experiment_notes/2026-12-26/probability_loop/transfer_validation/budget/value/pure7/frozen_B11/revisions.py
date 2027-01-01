from experiment import *
from evidence7 import popularity

def inspect(s):
    k=terminal(s,'oploc')
    i,a,D=s.i,s.a,s.D
    z=layers(s)
    m,h,ex,country,fine,w,*_=z
    oc=popularity(s.cc)
    aux=s.spec
    ks=s.cc[i,k]
    same=(s.cc[i,a]==ks)&(ks!=0)
    da=D[i,a]
    dk=D[i,k]
    y={'base':k}
    for cutoff,dist in [(750,2500),(200,750),(2500,1e5)]:
        msk=(D[i,a,k]>cutoff)&(D[i,a,k]<=dist)
        prev=(da[:,:6]<=750).sum(1)
        new=(dk[:,:6]<=750).sum(1)
        cond={'country':same,'prior':oc[i,k]>oc[i,a],'solo':(dk[:,:6]<=750).sum(1)<=1,
            'major':(prev>=3)&(new<prev),'vacant':~s.spec[i,k],
            'abroad':(dk[:,6]>750)&(~s.spec[:,7]|(dk[:,7]>750)),
            'both':(prev>new)&(~s.spec[i,k]),'default':(oc[i,k]>=.25),
            'single':(s.H[i,k]<s.H[i,a]),'q':(dk[:,0]>750)&(da[:,0]<=750),
            'weak':((da[:,:6]<=200).sum(1)>(dk[:,:6]<=200).sum(1)),
            'bigger':(m[i,a]>m[i,k]),
            'coarse':(ex[i,k]>ex[i,a]+1)}
        for tag,w in cond.items():y[str(cutoff)+tag]=np.where(msk&w,a,k)
    return y
if __name__=='__main__':
    y=gains(inspect)
    disp({k:v-y['base'] for k,v in y.items() if not k.startswith('2500')})
