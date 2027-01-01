from locked9 import *
for name in ['disjoint','original']:
 b=cohort7(name);s=visible(b);i=b.i;D=b.D;k=decide(s)
 for col in [2,4]:
    hit=b.hit[:,:,col]*s.ok
    end=hit[i,k]
    print(name,col)
    for label,m in [('n',b.paid),('no',~b.paid),('coarse',s.v&~s.spec[:,7]),('unc',s.text[:,:6].sum(1)<=3),('all',i>=0)]:
        can=(1-end)*hit.max(1)*b.med[:,col]*m
        print(label,can.sum(),(hit[can>0,:6].sum(1)>0).sum(),*hit[can>0,6:8].sum(0),(hit[can>0,9:].sum(1)>0).sum())
