from paired import *
def compare(ds):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 be,af=stage(b,f,pilot,p)
 precise=signals(initial(b))[2][0]
 be=be-.15*precise
 af=af-.15*precise[:,None]
 for charge in [.4,.5,.65,.75]:
  for wt in [0,.25,.5,1]:
   q=stop(b,pilot,p,be,af,f.n0,.175,charge,weight=wt)
   v,n=sum(q>=2),sum(q%2)
   my=plan(b,pilot,p,be,af,f.n0,v,n,'myopic')
   y=h[q,b.i]
   yield (charge,wt),q,y-h[match(b,f,q),b.i],y-h[my,b.i],y-ref['eight'],y-h[0]
if __name__=='__main__':
 for items in zip(*map(compare,sets)):
  key=items[0][0]
  print(key,'min',*[int(u[2].sum(0).min()) for u in items],'my',*[int(u[3].sum()) for u in items],'vs8',items[3][4].sum(0),'vs8 last',items[1][4][:,4].sum())
