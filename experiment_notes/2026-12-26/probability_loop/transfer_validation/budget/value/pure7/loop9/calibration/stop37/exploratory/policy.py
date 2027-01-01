"""No labels: finite-horizon query policy from initial 7B predictions and a cross-cohort observation histogram."""
from stopdata import *
from evidence7 import opinion,combine
from dataclasses import dataclass
from types import SimpleNamespace as NS
def initial(b):
 i=b.i
 return NS(i=i,a=b.a,tie=b.tie,D=b.D[:,:7,:7],text=b.text[:,:7],co=b.co[:,:7],spec=b.spec[:,:7])
def signals(x):
 i,a=x.i,x.a
 da=x.D[i,a]
 g=da[:,6]
 D=da[:,:6]
 local=np.array([(D<=k).sum(1)/6 for k in (1,25,200,750,2500)])
 city=x.spec[:,6]&x.text[:,6]
 return g,D,local,city
def features(x):
 g,D,l,c=signals(x)
 band=np.searchsorted([1,25,200,750,2500],g)
 a=2*band+c
 d=4*a+np.searchsorted([1,3,5],(D<=750).sum(1))
 e=d*4+np.searchsorted([1,3,5],(D<=25).sum(1))
 f=e*2+(x.text[:,:6].sum(1)>3)
 return np.column_stack([a,d,e,f])
@lru_cache(None)
def history(ds):
 b=cohort7(ds)
 return features(initial(b)),obs(b),b.group
@lru_cache(None)
def prior_stop(ds):
 b=cohort7(ds)
 src=[k for k in DEV if k!=(ds if ds in DEV[:2] else 'original')]
 xx,z,g=map(np.concatenate,zip(*(history(k) for k in src)))
 ban=b.group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
 keep=~np.isin(g,ban)
 assert not np.intersect1d(g[keep],ban).size
 return freqbank(xx[keep],z[keep],np.ones((keep.sum(),1)),features(initial(b)))[0]
def after_v(b,v):
 # Only index acquired images. Unpaid items retain a sentinel response.
 i=b.i[v]; a=b.a[v]; d=b.D[i,7,:7]
 z=np.full(len(v),-1)
 aa=d[np.arange(len(i)),a]<=750
 gg=d[:,6]<=750
 z[v]=np.select([~b.spec[v,7],~b.text[v,7],aa&gg,aa,gg,d[:,:6].min(1)<=750,b.conf[v,0]>=.7],[0,1,2,3,4,5,6],7)
 return z
def utility(x,p,sl=True,dst=True):
 g,D,l,c=signals(x)
 f=feature(x,sl,dst)
 conf,conflict=f[:2]
 # Responses can narrow a city to a street, repair a regional error, or displace a correct region.
 tight,city,region,near,wide=l
 agree=1/(1+(g/200)**2)
 loc=(city+.5*region)/1.5
 repair=loc*(.5+.5*agree)*(1-.5*tight)
 spread=1-wide
 gap=1/(1+(2000/np.maximum(g,1))**2)
 n0=gap+.25*spread*(~c)
 # Conditional N gain drops after a corroborated V. Unsupported switches have a downside.
 nn=n0[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
 local_gain=repair[:,None]*np.array([0.,0.,1.,1.,.25,.25,0.,0.])
 coarse=(conflict+spread)[:,None]*np.array([0.,0.,.1,.5,.5,.25,.1,.0])
 harm=conf[:,None]*np.array([0.,0.,0.,0.,.5,.25,1.,1.])*(1.-near[:,None]*.5)
 return NS(local=(p*local_gain).sum(1),repair=(p*coarse).sum(1),risk=(p*harm).sum(1),
           near=near,loc=loc,conf=conf,g=g,p=p,n0=n0,nn=nn,simple=immediate(x,sl,dst))
def bellman(f,price=.5):
 # A skipped V retains the option to purchase N before stopping.
 return (f.p*np.maximum(f.nn-price,0)).sum(1)-np.maximum(f.n0-price,0)
def buy(b,q,n):
 if n==0:return np.zeros(len(b.i),bool)
 return take(q,b.i>=0,b.tie,int(n))
def second(b,f,v,count):
 z=after_v(b,v)
 j=np.where(v,z,0)
 r=np.where(v,f.nn[b.i,j],f.n0)
 return buy(b,r,count)
def quota(b,f,q,fraction):
 v=buy(b,q,round(len(b.i)*fraction))
 n=second(b,f,v,b.nlim)
 return 2*v+n
def candidates(f):
 yield 'simple',f.simple
 yield 'tight',f.loc
 yield 'local',f.local
 yield 'gain',f.local+.25*(f.repair-f.risk)
 yield 'net',f.local+.25*(f.repair-f.risk)+.25*bellman(f)
 yield 'mix',f.simple+.25*(f.local+f.repair-f.risk+bellman(f))
 yield 'mix0',f.simple+.25*(f.local+f.repair-f.risk)
