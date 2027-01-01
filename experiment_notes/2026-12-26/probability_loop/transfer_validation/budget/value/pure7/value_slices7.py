from signals7 import *
for name in DEV:
 b=enrich(load7(name),name);i=b.i;s=visible(b);D=b.D;da=D[i,b.a]
 t=outcomes(b,1,1);u=b.hit[i,t];h=u[2+b.paid.astype(int),i]-u[b.paid.astype(int),i]
 n=u[2*b.v+1,i]-u[2*b.v,i]
 print(name)
 for key,m in [('coarse',~b.spec[:,7]),('empty',b.spec[:,7]&~b.text[:,7]),('ok',b.spec[:,7]&b.text[:,7]),('new',(D[:,7,:7].min(1)>2500)),('agree',(da[:,6]<=200)),('weak',b.conf[:,0]<.6),('strong',b.conf[:,0]>=.8),('exact',D[:,6,7]<25),('blank',~b.text[:,6]),('freq',popularity(s.cc)[i,b.a]>.2)]:
  print(key,'V',h[m&b.v].sum(0),'N+',n[m&b.paid&b.v].sum(0),'N-',n[m&~b.paid&b.v].sum(0))
