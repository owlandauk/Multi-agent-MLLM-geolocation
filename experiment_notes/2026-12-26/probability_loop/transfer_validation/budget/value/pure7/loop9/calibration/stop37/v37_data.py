from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from locked37 import *
from functools import lru_cache
sets=('im2gps3k','yfcc4k','complete','disjoint')
@lru_cache(None)
def load(ds):
 b=scoring37(ds)
 with np.load(F37/ds/'arms.npz') as z:
  assert str(z['model'])=='ccc3822e91c6d8268bb7628864ae8492cfabcc4c8cda4043fc0b4dee333af8dd'
  T=z['t111']
  f=z['tfive'][0]
  q=z['q111'];r=z['n111']
  m=routes(b,q,r)
  sr=routes(b,z['qsimple'],z['nsimple'])
  c=z['tC11'][2*b.v+b.paid,b.i]
 h=b.hit[b.i,T]
 return b,T,h,dict(five=b.hit[b.i,f],eight=b.med,full=h[m,b.i],simple=h[sr,b.i],c11=b.hit[b.i,c])
if __name__=='__main__':
 for ds in sets:
  b,t,h,ref=load(ds)
  print(ds,len(b.i),b.vlim,b.nlim,len(np.unique(b.group)))
  for k,y in {**ref,'base':h[0],'N':h[1],'V':h[2],'VN':h[3]}.items():
   print(k,(y-ref['five']).sum(0),y.sum()-ref['five'].sum())
  print('full counts',ref['full'].sum(0))
