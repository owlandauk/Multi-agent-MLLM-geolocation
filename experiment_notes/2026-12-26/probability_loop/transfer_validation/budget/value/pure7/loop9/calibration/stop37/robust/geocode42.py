from contrast42 import *
from v37_data import visible,access37,lookup15,points37,geoinfo,RADII
def stats(ds,m):
 b,pos=source(ds); i=b.i
 t=load(ds)[1][m,i];k=np.where(t>=20,t-20,np.where(t>=14,t-14,t))
 old=pos[i,m]
 plain=b.P[i,k]
 off=~(i>=0)
 s=visible(b,m>=2,m%2==1)
 lex=access37(ds,b,visible(b,off,off)).places
 geoc=lookup15(ds,b)[1][:,:6]
 loc=geoc[i,np.minimum(k,5)]
 loc=np.where((k<6)[:,None]&np.isfinite(loc),loc,plain)
 for tag,x in [('plain',plain),('geoc',loc),('name',lex[i,k])]:
  near=geo(x[:,None],b.P[:,:7])
  dist=geo(x,old)
  prior=geo(old[:,None],b.P[:,:7])
  def diff(r):return ((near<=r)*1-(prior<=r)).sum(1)
  for key,scope in [('snapped',t>=14),('g',k==6),('direct',k<6)]:
   for label,check in [('all',i>=0),('exclusive',diff(750)>=0),('local',diff(200)>0),('os',diff(2500)>0)]:
    mask=scope&(dist>1)&check
    yield (tag,key,label),x,mask
if __name__=='__main__':
 data=[]
 for ds in sets:
  b,t,h,ref=load(ds)
  m=allocate(ds,robust_c(ds,name=.5,revisit=.5))[0]['plan']
  old=h[m,b.i]
  data.append({k:((geo(x,b.gt)[:,None]<=RADII)-old)[mask].sum(0) for k,x,mask in stats(ds,m)})
 for k in data[0]:
  z=np.stack([r[k] for r in data])
  if z[3].sum()>0 or z[:3].sum()>0:print(k,*z,flush=True)
