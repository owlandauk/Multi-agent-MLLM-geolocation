from stoprule import *
def parameters(b,f,pilot,scale=.5,weight=1):
 seen=pilot.sum()
 specific=(1+b.spec[pilot,7].sum())/(2+seen)
 # Probability of meaningful regional disagreement among the direct replies.
 diverse=1-f.near
 before,after=values(f,specific,scale)
 # A diffuse response increases the need for the hierarchy to identify the region.
 rare=weight*(diverse+.1)
 return before, before[:,None]+(after-before[:,None])*rare[:,None]
def trial(ds):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 for price in [.125,.2]:
  for boost in [.5,1,2]:
   be,af=parameters(b,f,pilot,boost)
   def policy(mode):return stop(b,pilot,p,be,af,f.n0,price,.65,mode)
   q=policy('plan')
   y=h[q,b.i]
   v,n=sum(q>=2),sum(q%2)
   my=plan(b,pilot,p,be,af,f.n0,v,n,'myopic')
   yield (price,boost),q,y-h[match(b,f,q),b.i],y-h[my,b.i],y-ref['eight'],y-h[0]
if __name__=='__main__':
 for ds in sets:
  print(ds)
  for key,q,d,c,x,r in trial(ds):
   print(key,round(cost(q),2),'both',sum(q==3),'vs8 last',x[:,4].sum(),'simple',d.sum(0),'my',c.sum(0),'harm',(r<0).sum())
