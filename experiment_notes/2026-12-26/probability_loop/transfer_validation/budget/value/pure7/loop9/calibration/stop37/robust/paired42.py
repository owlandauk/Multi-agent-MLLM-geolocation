from contrast42 import *
from blend_bellman import combined,run
from candidate_stop37 import evaluation2

def strategies(ds,seed=None):
 for name,hi,rv,price in [(.5,0,.5,0),(.5,0,.5,.5),(1,-.5,-.5,0)]:
  yield (name,hi,rv,price),robust_c(ds,seed=seed,name=name,hierarchy=hi,revisit=rv,price=price)
def compare(ds):
 b=source(ds)[0];w=world42(ds)
 base=combined(ds,w,PRICES,.5,.5,.5)
 prev=allocate(ds,base)[0]['plan']
 for label,c in strategies(ds):
  a,o=allocate(ds,c)
  m=a['plan']
  y=score(ds,dict(**a,prev=prev))
  keys=['five','eight','myopic','simple','tight','prev']
  z=bootstrap(y,b.group,keys)
  print(ds,label,'joint',round((z[:,:2]>0).all((1,2)).mean(),4),'win/net',(z[:,2:]>0).all(2).mean(0).round(3),(z[:,2:].sum(2)>0).mean(0).round(3),'my',(y['plan']-y['myopic']).sum(0),'prev',(y['plan']-y['prev']).sum(0),flush=True)
if __name__=='__main__':
 for ds in sets:compare(ds)
