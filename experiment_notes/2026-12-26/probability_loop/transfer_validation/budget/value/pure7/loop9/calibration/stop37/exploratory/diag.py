from stopdata import *
for ds in sets:
 b,t,h,ref=load(ds)
 i=b.i;dg=b.D[i,b.a,6]; x=b.D[i,b.a,:6];da=(x<25).sum(1)
 conf=(x<750).sum(1)
 q=immediate(b,True,True)
 print(ds)
 band=np.select([(dg<=25)&(da>=4),dg<=25,(dg<=750)&(conf>=4),dg<=750,dg<=2500,conf>=4],[0,1,2,3,4,5],6)
 for k in range(7):
  y=band==k
  a=h[2,y]-h[0,y];n=h[1,y]-h[0,y]
  print(k,y.sum(),'V',a.sum(0), 'N',n.sum(0),'q',np.round(np.mean(q[y]),2))
