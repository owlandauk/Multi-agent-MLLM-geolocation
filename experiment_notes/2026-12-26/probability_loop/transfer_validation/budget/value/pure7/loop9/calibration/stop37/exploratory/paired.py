from selectstop import *
def paired(y,groups,reps=4000,seed=30001228):
 _,gi=np.unique(groups,return_inverse=True)
 ng=gi.max()+1
 diff=np.stack([y['stop']-y[k] for k in ['five','eight','simple','myopic','tight','full']],1)
 z=np.zeros((ng,6,5),np.int32)
 np.add.at(z,gi,diff)
 active=z.any((1,2))
 rng=np.random.default_rng(seed)
 out=[]
 for j in range(0,reps,128):
  draws=rng.integers(ng,size=(min(reps-j,128),ng))
  mass=np.bincount((draws+ng*np.arange(len(draws))[:,None]).ravel(),minlength=ng*len(draws)).reshape(-1,ng)
  counts=mass[:,active].astype(float)@z[active].reshape(active.sum(),-1).astype(float)
  out.append(counts.reshape(-1,6,5))
 v=np.concatenate(out)
 return (v>0).all(2).mean(0), (v[:,:2]>0).all((1,2)).mean(), (v.sum(2)>0).mean(0)
if __name__=='__main__':
 for ds in sets:
  b,t,h,m,y=predict(ds)
  print(ds,'V,N',sum(m['stop']>=2),sum(m['stop']%2),'cost',cost(m['stop']),cost(m['full']))
  for k in ['stop','full','simple','myopic']:
   d=y[k]-y['base']
   print(k,y[k].sum(0),'fix',(d>0).sum(),'harm',(d<0).sum(),'net',d.sum())
  print('win',paired(y,b.group),flush=True)
