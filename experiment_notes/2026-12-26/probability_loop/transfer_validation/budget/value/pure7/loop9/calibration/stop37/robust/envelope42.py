"""Conservative spatial action. Stress-test shared modes by capping duplicate votes."""
from breakdown import *
from v37_data import visible,lookup15,access37,points37,geo,RADII
from scipy.special import expit
def unit(pt):
 a,b=np.moveaxis(np.deg2rad(pt),-1,0)
 return np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],axis=-1)
def toward(pt,other,fraction):
 r=unit(pt)
 q=unit(other)
 z=r+fraction[...,None]*(q-r)
 return np.rad2deg(np.stack([np.arctan2(z[...,2],np.hypot(z[...,0],z[...,1])),np.arctan2(z[...,1],z[...,0])],-1))
def evidence(ds,m):
 b,pos=source(ds); i=b.i
 v=m>=2;n=m%2==1
 s=visible(b,v,n)
 off=np.zeros_like(n)
 lex=access37(ds,b,visible(b,off,off)).places
 xy=np.where(s.ok[:,:,None],b.P,np.nan)
 base=pos[i,m]
 shift=geo(lex[:,:6],xy[:,:6])
 xy[:,:6]=np.where((shift<750)[:,:,None],lex[:,:6],xy[:,:6])
 valid=s.ok & (s.spec|(np.arange(14)<6))
 pts=np.where(valid[:,:,None],xy,np.nan)
 dist=geo(pts[:,:,None],pts[:,None])
 # Fractional multiplicity for repeated samples in the same prompt family.
 fam=np.array([0]*6+[1,2,-1]+[1]*5)
 dup=((dist<=25)&(fam[:,None]==fam)).sum(2)
 count=(dist<=25).sum(2)
 w=np.where(valid,1.,0.)
 w[:,6]*=1.5;w[:,7]*=2.
 return base,pts,dist,w,dup.clip(1),count.clip(1),s

def moves(ds,m):
 base,pts,dist,w,dup,count,s=evidence(ds,m)
 d=geo(base[:,None],pts)
 gap=(d>200)&(d<5000)
 i,j=np.where(gap)
 b=base[i];q=pts[i,j];g=d[i,j]
 for r in [200,750,2500]:
  keep=(g>r)&(g<r*1.95)
  x=i[keep];z=j[keep]
  # Move as little as possible while covering an alternative with a 10% margin.
  f=np.clip(1-.90*r/g[keep],0,.5)
  out=toward(b[keep],q[keep],f)
  alt=geo(out[:,None],pts[x])
  old=d[x]
  for power in [0.,.5,1.]:
   weights=w/dup**power
   weights/=weights.sum(1,keepdims=True).clip(1)
   support=(weights*(d<=25)).sum(1)
   guard=~(s.spec[:,7]&(d[:,7]<25))
   for mode,width in [('sharp',0.),('wide',.1)]:
    change=[]
    for h in RADII:
     def hit(y):
      if width==0:return (y<=h)*1.
      return np.nan_to_num(expit((h-y)/max(10,h*width)))
     change.append(((hit(alt)-hit(old))*weights[x]).sum(1))
    a=np.stack(change,1)
    for fine in [.1,.25,.5]:
     val=(a[:,2:]).sum(1)+fine*a[:,:2].sum(1)
     val=np.where((a[:,2:]>=-1.e-6).all(1)&guard[x],val,-1)
     best=np.zeros(len(d));np.maximum.at(best,x,val)
     good=(val>0)&(best[x]==val)
     idx=np.full(len(d),-1);idx[x[good]]=np.flatnonzero(good)
     chosen=np.where((idx>=0)[:,None],out[idx],base)
     yield (r,power,mode,fine),chosen,best,support

if __name__=='__main__':
 data=[]
 for ds in sets:
  b,t,h,ref=load(ds)
  a,_=policy(ds);m=a['plan'];start=h[m,b.i]
  result={}
  for key,chosen,best,support in moves(ds,m):
   delta=(geo(chosen,b.gt)[:,None]<=RADII).astype(int)-start
   for threshold in [.0,.2,.4]:
    result[key+(threshold,)]=delta[best>threshold].sum(0)
  data.append(result)
 for r in (200,750,2500):
  opts={k:np.stack([z[k] for z in data]) for k in data[0] if k[0]==r}
  for k,y in sorted(opts.items(),key=lambda z:(z[1][:3].sum(1).min(),z[1][:3].sum()),reverse=True)[:3]:
   print(k,*y,flush=True)
