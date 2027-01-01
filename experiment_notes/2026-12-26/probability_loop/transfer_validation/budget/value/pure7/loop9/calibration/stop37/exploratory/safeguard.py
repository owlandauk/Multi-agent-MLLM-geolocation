from costcheck import *
def coord(ds,b):
 off=np.zeros_like(b.i,bool)
 return points37(b,lookup15(ds,b),access37(ds,b,visible(b,off,off)).places)
def protect(b,t,m,pts):
 i=b.i
 src=t[0];dst=t[m,i]
 x=pts[i,src];y=pts[i,dst]
 gap=geo(x,y)
 v=m>=2;n=m%2==1
 s=visible(b,v,n)
 pp=np.where(s.ok[:,:,None],b.P,np.nan)
 old=geo(x[:,None],pp);new=geo(y[:,None],pp)
 def diff(r):return ((new<=r)*1-(old<=r))
 for r in [25,200,750]:
  danger=gap>r
  for k,signal in [('far',diff(2500)[:,:7].sum(1)<0),('near',diff(750)[:,:7].sum(1)<0),('all',i>=0),('noV',~s.spec[:,7]),('noCity',~s.text[:,7]),('alone',diff(750)[:,6:].sum(1)<=1),('weak',diff(2500).sum(1)<=0),('weakold',diff(2500)[:,:7].sum(1)>=0),('high',s.conf[:,0]>.7),('low',s.conf[:,0]<.7)]:
   for j,w in enumerate([m==2,m==1,m==3]):
    yield (r,k,j),danger&signal&w
if __name__=='__main__':
 data=[]
 for ds in sets:
  b,t,h,masks,y=evaluation(ds)
  q=masks['stop']
  d=y['base']-y['stop']
  data.append({k:d[m].sum(0) for k,m in protect(b,t,q,coord(ds,b))})
 for k in data[0]:
  y=np.stack([r[k] for r in data])
  if y[:3].sum(1).min()>=-1 and y[:3].sum()>4:print(k,*y)
