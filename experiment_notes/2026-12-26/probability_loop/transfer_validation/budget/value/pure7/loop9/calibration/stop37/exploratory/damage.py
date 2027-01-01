from policy import *
def detail(b,t,h,m,ds):
 empty=np.zeros(len(m),bool)
 coords=points37(b,lookup15(ds,b),access37(ds,b,visible(b,empty,empty)).places)
 i=b.i;k=t[m,i];j=t[0]
 y=coords[i,k];x=coords[i,j]
 gap=geo(y,x)
 old=geo(x[:,None],b.P[:,:7]);new=geo(y[:,None],b.P[:,:7])
 def diff(r):return ((new<=r)*1-(old<=r)).sum(1)
 return gap,old,new,diff
if __name__=='__main__':
 for ds in sets:
  b,t,h,ref=load(ds)
  f=utility(initial(b),prior_stop(ds))
  m=quota(b,f,dict(candidates(f))['net'],.5)
  y=h[m,b.i]
  print(ds,'base',h[0].sum(0),'delta',(y-h[0]).sum(0))
  gap,old,new,diff=detail(b,t,h,m,ds)
  for tag,mask in [('N',m==1),('V',m==2),('VN',m==3)]:
   print(tag,mask.sum(),(y-h[0])[mask].sum(0))
   for key,a in [('lose',diff(750)<0),('equal',diff(750)==0),('win',diff(750)>0)]:
    z=mask&a&(gap>200)
    print(key,z.sum(),(y-h[0])[z].sum(0))
