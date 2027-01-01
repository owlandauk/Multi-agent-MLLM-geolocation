from policy import *
if __name__=='__main__':
 for ds in sets:
  b,t,h,ref=load(ds)
  f=utility(initial(b),prior_stop(ds))
  print(ds,'V,N',len(b.i),b.nlim,flush=True)
  for frac in [.3,.5,.65]:
   y={}
   for k,q in candidates(f):
    m=quota(b,f,q,frac)
    y[k]=h[m,b.i]
   print(frac,'simple-full',(y['simple']-ref['full']).sum(0),'vs simple',*(k+str((w-y['simple']).sum(0).tolist()) for k,w in y.items() if k not in ('simple','local')))
