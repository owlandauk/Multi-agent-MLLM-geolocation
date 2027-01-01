"""Fixed operating point. Re-run each policy with paired photographer draws and reallocated budgets."""
from candidate_stop37 import *
def verify(ds):
 b,t,h,m,y=evaluation2(ds)
 q=m['stop'];i=b.i
 off=np.zeros_like(i,bool)
 bl,_,_,_,f,pilot,p=program(ds)
 assert np.all(q[pilot]>=2)
 # Poison unseen answers and strip comparison metadata. Re-run without scoring inputs.
 x=NS(i=i,a=b.a,tie=b.tie,vlim=b.vlim,nlim=b.nlim,D=b.D.copy(),co=b.co.copy(),text=b.text.copy(),spec=b.spec.copy())
 x.D[:,7,:]=x.D[:,:,7]=-111
 x.D[:,8,:]=x.D[:,:,8]=-111
 x.D[q%2==0,9:,:]=-111
 x.D[q%2==0,:,9:]=-111
 x.spec[~pilot,7]=~x.spec[~pilot,7]
 x.text[:,7:]=~x.text[:,7:]
 x.co[:,7:]=0
 g=utility(initial(x),priors(ds)[0])
 a,be,af=compute(x,g,p,pilot)
 assert np.array_equal(a,q)
 assert all(np.array_equal(np.bincount((u>=2).astype(int)),np.bincount((q>=2).astype(int))) and sum(u%2)==sum(q%2) for k,u in m.items() if k!='full')
 for arm,u in m.items():
  k=t[u,i]
  assert not np.any((k==8)|((k==7)&(u<2))|((k>=9)&(k<14)&(u%2==0)))
  assert np.isfinite(y[arm]).all()
 return b,t,h,m,y,f,pilot,p,be,af

def reallocate(ds,reps=4000):
 b,t,h,m,y,f,pilot,p,be,af=verify(ds)
 i=b.i; q=m['stop']
 print(ds,'V,N',sum(q>=2),sum(q%2),'cost reduction',round(100*(1-cost(q)/cost(m['full'])),2))
 for k in ['stop','full','simple','myopic','tight','static','five','eight']:
  print(k,y[k].sum(0),'delta',(y['stop']-y[k]).sum(0))
 for k in ['stop','full','simple']:
  d=y[k]-y['base']
  print(k,'fix',(d>0).sum(),'harm',(d<0).sum(),'img harm',(d<0).any(1).sum(),'img fix',(d>0).any(1).sum())
 # Conditions on empirical pilot, unlabeled background, terminal tables and observation priors.
 # The frequency at which each observation is selected is recomputed in every bootstrap.
 price=.175
 signal=(p*np.maximum(af-price,0)).sum(1)-np.maximum((p*af).sum(1)-price,0)
 nr=f.n0+.25*np.where(pilot,0.,signal)
 def order(score):return np.lexsort((b.tie,-score))
 def top(w,idx,n):
  cnt=w[idx]; out=np.empty_like(w)
  out[idx]=np.minimum(cnt,np.maximum(0,n-cnt.cumsum()+cnt))
  return out
 o=order(nr); o0=order(f.n0); simple=order(f.simple); tight=order(f.loc)
 # These arrays are counterfactual, read only on the branch that purchases each response.
 z=event_n(b,i>=0)
 n_after=f.nn[i,after_v(b,i>=0)]
 j=np.lexsort((np.tile(b.tie,2),-np.r_[f.n0,n_after]))
 v0=(be>price)|pilot; v1=(af[i,z]>price)|pilot
 def compact(r):
  idx=np.flatnonzero(r.any(1))
  return idx,r[idx].astype(np.int64)
 def inner(w,entry):
  idx,r=entry
  return w[idx]@r
 def maskv(r):return h[2*v1+1,i]-h[0,i] if r else h[2*v0,i]-h[0,i]
 base,extra=compact(maskv(False)),compact(maskv(True)-maskv(False))
 refs=[compact(h[0]-y[k]) for k in ('five','eight','full')]
 dv=compact(h[2]-h[0])
 dn=compact((h[1::2]-h[::2]).reshape(-1,5))
 def draw(w,check=False):
  nc=min(w[b.paid].sum(),w[nr>.5].sum())
  n=top(w,o,nc)
  v=(w-n)*v0+n*v1
  vc=v.sum()
  assert vc<=round(b.vlim*w.sum()/len(i))
  main=inner(w,base)+inner(n,extra)
  assert n.sum()==nc
  if check:assert np.array_equal(2*v+n,q)
  result=[main+inner(w,r) for r in refs]
  for key,idx in [('simple',simple),('tight',tight)]:
   u=top(w,idx,vc)
   r=top(np.r_[w-u,u],j,nc)
   result.append(main-inner(u,dv)-inner(r,dn))
   if check:assert np.array_equal(2*u+r[:len(i)]+r[len(i):],m[key])
  return np.stack(result)
 a=draw(np.ones(len(i),int),True)
 assert np.array_equal(a,np.stack([(y['stop']-y[k]).sum(0) for k in ['five','eight','full','simple','tight']]))
 _,g=np.unique(b.group,return_inverse=True)
 ng=g.max()+1
 rng=np.random.default_rng(30001228)
 out=np.stack([draw(np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]) for _ in range(reps)])
 print('joint vs 7+8',np.mean((out[:,:2]>0).all((1,2))),'wins',(out>0).all(2).mean(0),'net',(out.sum(2)>0).mean(0),flush=True)
if __name__=='__main__':
 for ds in sets:reallocate(ds)
