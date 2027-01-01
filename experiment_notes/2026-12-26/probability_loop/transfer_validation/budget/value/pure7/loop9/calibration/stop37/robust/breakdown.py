from shadow42 import *
def policy(ds):
 c=stack(ds)
 return allocate(ds,reprice(c,np.zeros(2)))
if __name__=='__main__':
 for ds in ['complete','disjoint']:
  a,o=policy(ds); y=score(ds,a);m=a['plan']
  b,pos=source(ds); i=b.i; h=y['plan'];d=geo(pos[i,m,None],b.P[:,:7])
  _,t,_,_=load(ds)
  k=t[m,i]
  groups={'all':m>=0,'G':k==6,'V':k==7,'direct':k<6,'snap':k>=14,'names':(k>=9)&(k<14)}
  dd=b.D[i,b.a,:6]; region=(dd<=750).sum(1)
  g=b.D[i,b.a,6]
  groups.update(tight=(g<=25),middle=(g>25)&(g<=750),cross=(g>750)&(g<=2500),far=(g>2500),
                weak=region<3,alone=(d<=750).sum(1)<2,denied=(d[:,6]>2500),distant=(d[i,b.a]>2500))
  print(ds)
  for tag,mask in groups.items():
   diff=h[mask]-y['eight'][mask]
   print(tag,mask.sum(),diff.sum(0),'loss',(diff<0).sum(0))
