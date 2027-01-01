from robuststop import *
@lru_cache(None)
def state(ds):return program(ds)
def make(ds,seed,rule,rate=.05):
 b,t,h,ref,f,pilot,quality,p=state(ds)
 u=np.random.default_rng(seed).random(len(b.i)) if seed is not None else np.zeros(len(b.i))
 if rule=='uniform':q=u
 if rule=='dense':q=f.loc+u*.01
 if rule=='opportunity':q=f.local+.25*(f.repair-f.risk)+.01*u
 if rule=='mixed':q=np.where(u>.975,u,f.local+.25*(f.repair-f.risk))
 if rule=='split':
  pilots=buy(b,u,round(rate*len(u)/2))
  q=pilots*5+f.loc+.01*u
 if rule=='gap':q=f.n0+.05*u
 return buy(b,q,round(rate*len(q)))
def test(ds,seed,rule,rate):
 b,t,h,ref,f,_,_,p=state(ds)
 pilot=make(ds,seed,rule,rate)
 m,be,af=compute(b,f,p,pilot,.25)
 v,n=sum(m>=2),sum(m%2)
 y=h[m,b.i]
 my=plan(b,pilot,p,be,af,f.n0,v,n,'myopic')
 return np.stack([(y-h[match(b,f,m),b.i]).sum(0),(y-h[my,b.i]).sum(0),
    (y-h[match(b,f,m,f.loc),b.i]).sum(0),(y-ref['eight']).sum(0),
    (y-ref['full']).sum(0),np.repeat(cost(m),5)])
if __name__=='__main__':
 for ds in sets:
  print(ds,flush=True)
  for rule,rate in [('uniform',.02),('uniform',.1),('opportunity',.05),('dense',.05),('mixed',.05),('split',.05),('gap',.05)]:
   v=np.stack([test(ds,s,rule,rate) for s in range(10)])
   d=v.mean(0)
   print(rule,rate,'S',d[0].round(1),'wins',(v[:,0]>0).all(1).sum(),'M,T,8last,cost',np.round([d[1].sum(),d[2].sum(),d[3,4],d[5,0]],1))
