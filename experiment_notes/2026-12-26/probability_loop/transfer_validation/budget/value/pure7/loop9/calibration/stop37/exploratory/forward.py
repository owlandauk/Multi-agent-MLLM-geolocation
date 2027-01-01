from names import *
for ds in sets:
 b,t,h,ref,f,pilot,quality,p=program(ds)
 print(ds,'specificity',round(quality,3))
 for frac in [.45,.60]:
  vc=round(len(b.i)*frac);nc=b.nlim
  simple=quota(b,f,f.simple,frac)
  for boost in [.25,.5,1.]:
   before,after=values(f,quality,boost)
   def masks(mode):return plan(b,pilot,p,before,after,f.n0,vc,nc,mode)
   q=masks('plan')
   y=h[q,b.i]
   print(frac,boost,'both',sum(q==3),'simple',(y-h[simple,b.i]).sum(0),'full',(y-ref['full']).sum(0),'myopic',(y-h[masks('myopic'),b.i]).sum(0))
