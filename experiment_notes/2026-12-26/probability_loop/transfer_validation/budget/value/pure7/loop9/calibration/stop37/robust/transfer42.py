"""Model a common regional hallucination via misplaced probability on common modes."""
from shadow42 import *
from evidence7 import popularity

def alias(x):
 d=x.D[x.i,x.a,:6]
 local=(d<25).sum(1)/6
 spread=(d>750).sum(1)/6
 far=(d>2500).sum(1)/6
 g=x.D[x.i,x.a,6]
 freq=popularity(x.co)
 af=freq[x.i,x.a];gf=freq[:,6]
 bias=np.maximum(af,gf)
 return dict(bias=bias,anchor=af,geocode=gf,same=(local*(g<25)),echo=local*bias,
   swing=spread*(1+(g>750)),far=far,off=far*bias,remote=(g>2500)*bias,
   raw=(d[:,0]>750)*1.,separate=(x.co[x.i,x.a]!=x.co[:,6])*1.,
   local=(g<750)*spread,near=(g<25)*far)
def adjust(c,delta,key,kind):
 # Incremental adjustment applied to states whose prediction includes the action.
 one=c.tables.one.copy()
 later={k:v.copy() for k,v in c.tables.later.items()}
 for a in key:
  one[:,a-1]+=delta
  later[3-a]+=delta[:,None]
 first={k:v.copy() for k,v in c.first.items()}
 for a in key:first[a]+=delta[:,None]
 return NS(**(vars(c)|dict(tables=NS(one=one,later=later),first=first)))
def probe(ds):
 b,pos=source(ds);c=stack(ds)
 p=np.zeros(2);signals=alias(initial(b))
 for (key,act) in [('N',[1]),('V',[2])]:
  for tag,raw in signals.items():
   r=raw/max(np.max(raw),1.e-6)
   for weight in [-.5,.5,1.]:
    a=adjust(c,.01*weight*r,act,key)
    w=reprice(a,p)
    m,o=replay(b,pos,w,p,CAP[ds],chunk=256)
    yield (key,tag,weight),m

if __name__=='__main__':
 result=[]
 for ds in sets:
  b,t,h,ref=load(ds)
  base=allocate(ds,reprice(stack(ds),np.zeros(2)))[0]['plan']
  old=h[base,b.i]
  result.append({k:(h[m,b.i]-old).sum(0) for k,m in probe(ds)})
  print(ds,flush=True)
 for k in result[0]:
  y=np.stack([r[k] for r in result])
  if (y[:3].sum(1).min()>=-2 and y[:3].sum()>0) or y[3].sum()>=6:print(k,*y)
