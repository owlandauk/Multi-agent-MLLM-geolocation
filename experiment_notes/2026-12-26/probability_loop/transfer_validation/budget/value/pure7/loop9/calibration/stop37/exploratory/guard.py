from names import *
from scipy.spatial import cKDTree
def embed3(pt):
 lat,lon=np.moveaxis(np.deg2rad(pt),-1,0)
 return np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],-1)
def points(ds,b):
 off=np.zeros_like(b.i,bool)
 return points37(b,lookup15(ds,b),access37(ds,b,visible(b,off,off)).places)
@lru_cache(None)
def prep(ds):
 b,t,h,ref=load(ds)
 pts=points(ds,b)
 def freq(r):
  init=b.P[:,:7].reshape(-1,2)
  tree=cKDTree(embed3(init[np.isfinite(init).all(1)]))
  valid=np.isfinite(pts).all(2)
  counts=np.zeros(valid.shape)
  counts[valid]=tree.query_ball_point(embed3(pts[valid]),2*np.sin(r/12742),return_length=True)
  return counts
 return pts,freq(25),freq(750),freq(2500)
def evidence(ds,b,src,dst,m):
 # Never read coordinates of other branches. Density references are the initial replies only.
 pts,*freq=prep(ds)
 i=b.i
 v=m>=2;n=m%2==1
 def allowed(k):return (k!=8)&((k!=7)|v)&((k<9)|(k>=14)|n)
 assert allowed(src).all() and allowed(dst).all()
 x=pts[i,src];y=pts[i,dst]
 gap=geo(x,y)
 hist=[np.log((5+h[i,dst])/(5+h[i,src])) for h in freq]
 s=visible(b,v,n)
 pp=np.where(s.ok[:,:,None],b.P,np.nan)
 old=geo(x[:,None],pp);new=geo(y[:,None],pp)
 def diff(r):return ((new<=r)*1-(old<=r))
 def support(d,r):
  w=1/(1+(d/r)**2)
  w=np.nan_to_num(w)*np.where(s.spec|(np.arange(14)<6),1.,.25)
  # Saturating vote within each prompt family
  return w[:,:6].mean(1)+w[:,6]+w[:,7]+w[:,9:].mean(1)
 delta=sum(support(new,r)-support(old,r) for r in [200,750,2500])
 return NS(gap=gap,old=old,new=new,hist=hist,diff=diff,delta=delta)
def guards(e):
 a,b,c=e.hist
 for r in [25,200,750,2500]:
  movable=e.gap>r
  for k,mask in [('all',True),('hub',b>.5),('near',a>.5),('far',c>.5),('rare',c<-.5),('support',e.delta<0),('weak',e.delta<.5),('excess',e.delta<b),('alone',e.diff(750)[:,6:].sum(1)<=1),('weakfar',e.diff(2500)[:,:7].sum(1)<0)]:
   yield (r,k),movable&mask
if __name__=='__main__':
 data=[]
 for ds in sets:
  b,t,h,ref,f,pilot,quality,p=program(ds)
  q=plan(b,pilot,p,*values(f,quality,.5),f.n0,round(len(b.i)*.5),b.nlim)
  e=evidence(ds,b,t[0],t[q,b.i],q)
  d=(h[0]-h[q,b.i])
  data.append({k:d[mask].sum(0) for k,mask in guards(e)})
 for k in data[0]:
  y=np.stack([r[k] for r in data])
  if y[:3].sum(1).min()>=-2:print(k,*y)
