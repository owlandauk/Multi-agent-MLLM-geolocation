from names import *
def stop(b,pilot,p,before,after,r,price,penalty,mode='plan',weight=1.):
 # V and N prices are fixed in advance; no quota to fill. Exhausting the cap is optional.
 gain=(p*np.maximum(after-price,0)).sum(1)-np.maximum(before-price,0)
 nr=r+weight*np.where(pilot,0.,gain) if mode=='plan' else r
 n=buy(b,nr,min(int((nr>penalty).sum()),b.nlim))
 z=event_n(b,n)
 q=before.copy()
 if mode!='static':q[n]=after[n,z[n]]
 budget=min(b.vlim-pilot.sum(),int(((q>price)&~pilot).sum()))
 v=pilot|take(q,~pilot,b.tie,budget)
 return 2*v+n
def match(b,f,m,q=None):
 v=buy(b,f.simple if q is None else q,(m>=2).sum())
 return 2*v+second(b,f,v,(m%2).sum())
def cost(m):return 4.79173+14.1054*(m>=2).mean()+4.412*(m%2).mean()
def run():
 for ds in sets:
  b,t,h,ref,f,pilot,quality,p=program(ds)
  print(ds,'V,N limits',b.vlim,b.nlim)
  for price in [.1,.2,.3,.4]:
   before,after=values(f,quality,.5)
   def policy(mode):return stop(b,pilot,p,before,after,f.n0,price,.65,mode)
   q=policy('plan')
   y=h[q,b.i]
   print(price,round(cost(q),2),sum(q>=2),sum(q%2),'vs8',(y-ref['eight']).sum(0),'simple',(y-h[match(b,f,q),b.i]).sum(0),'now',(y-h[policy('myopic'),b.i]).sum(0))
if __name__=='__main__':run()
