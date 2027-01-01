from paired import *
def compute(b,f,p,pilot,wt=.25,ablation='full'):
 # The scalable value of future information is a dispersion, not the expected direction of the move.
 be,af=stage(b,f,pilot,p)
 precise=signals(initial(b))[2][0]
 be=be-.15*precise
 af=af-.15*precise[:,None]
 price=.175
 signal=(p*np.maximum(af-price,0)).sum(1)-np.maximum((p*af).sum(1)-price,0)
 if ablation=='raw':signal+=(np.maximum((p*af).sum(1)-price,0)-np.maximum(be-price,0))
 if ablation=='none':signal*=0
 nr=f.n0+wt*np.where(pilot,0.,signal)
 n=buy(b,nr,min(int((nr>.5).sum()),b.nlim))
 z=event_n(b,n)
 q=be.copy()
 q[n]=af[n,z[n]]
 budget=min(b.vlim-pilot.sum(),int(((q>price)&~pilot).sum()))
 v=pilot|take(q,~pilot,b.tie,budget)
 return 2*v+n,be,af
def evaluation2(ds,seed=None,weight=.25,mode='full'):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 if seed is not None:
  pilot=buy(b,np.random.default_rng(seed).random(len(b.i)),pilot.sum())
 m,be,af=compute(b,f,p,pilot,weight,mode)
 v,n=sum(m>=2),sum(m%2)
 masks={'stop':m,'myopic':plan(b,pilot,p,be,af,f.n0,v,n,'myopic'),
        'static':plan(b,pilot,p,be,af,f.n0,v,n,'static'),
        'simple':match(b,f,m),'tight':match(b,f,m,f.loc)}
 with np.load(F37/ds/'arms.npz') as z:masks['full']=routes(b,z['q111'],z['n111'])
 y={k:h[m,b.i] for k,m in masks.items()}
 y.update(five=ref['five'],eight=ref['eight'],previous=ref['simple'],base=h[0])
 return b,t,h,masks,y
if __name__=='__main__':
 for ds in sets:
  print(ds,flush=True)
  for mode,wt in [('none',0),('raw',.25),('full',.25),('full',1)]:
   out=[]
   for seed in [None,*range(12)]:
    b,t,h,m,y=evaluation2(ds,seed,wt,mode)
    out.append(np.stack([(y['stop']-y[k]).sum(0) for k in ['simple','myopic','tight','eight']]))
   d=np.stack(out)
   print(mode,wt,'simple',d[0,0],'my',d[0,1],'repeats',np.sum((d[1:]>0).all(2),0),'mean net',d[1:].sum(2).mean(0).round(1))
