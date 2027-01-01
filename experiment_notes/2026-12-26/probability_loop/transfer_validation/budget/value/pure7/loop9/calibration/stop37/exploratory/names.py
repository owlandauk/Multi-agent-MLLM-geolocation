from policy import *
def event_n(b,n):
 i=b.i[n]
 a=b.a[n]
 d=b.D[i,9:,:]
 # Distinguish replies reinforcing G, supporting A, a third cluster and a diffuse response.
 pos=np.arange(len(i))
 g=(d[:,:,6]<=750).sum(1)
 direct=(d[pos,:,a]<=750).sum(1)
 cl=(d[:,:,9:]<=750).sum(2).max(1)
 z=np.full(len(n),-1)
 z[n]=np.select([(g>=3)&(direct>=3),direct>=3,g>=3,cl>=3,g>direct,g<direct],[0,1,2,3,4,5],6)
 return z
@lru_cache(None)
def hnames(k):
 b=cohort7(k)
 return features(initial(b)),event_n(b,b.i>=0),b.group
@lru_cache(None)
def nprior(ds):
 b=cohort7(ds)
 src=[k for k in DEV if k!=(ds if ds in DEV[:2] else 'original')]
 xx,z,g=map(np.concatenate,zip(*(hnames(k) for k in src)))
 ban=b.group if ds in DEV[:2] else np.load(ref.ROOT/'yfcc26k.npz')['group']
 keep=~np.isin(g,ban)
 assert not np.intersect1d(g[keep],ban).size
 return freqbank(xx[keep],z[keep],np.ones((keep.sum(),1)),features(initial(b)))[0][:,:7]
def diagnostic():
 for ds in sets:
  b,t,h,ref=load(ds);i=b.i
  f=utility(initial(b),prior_stop(ds))
  n=buy(b,f.n0,b.nlim)
  z=event_n(b,n)
  print(ds,'N',n.sum())
  for j in range(7):
   s=z==j
   print(j,s.sum(),(h[1]-h[0])[s].sum(0),(h[3]-h[1])[s].sum(0),(h[2]-h[1])[s].sum(0))
if __name__=='__main__':diagnostic()

def probe(b,f,rate=.05):
 # ID-based ordering independent of answers and scores. Probes count toward the V budget.
 pilot=buy(b,np.zeros(len(b.i)),round(rate*len(b.i)))
 measured=(b.spec[pilot,7]&b.text[pilot,7]).sum()
 specificity=(measured+1)/(pilot.sum()+2)
 return pilot,specificity
def values(f,quality,boost=.5,penalty=.25):
 novel=(f.p[:,3:].sum(1)+.25)
 spread=f.n0.clip(0,1)
 risk=penalty*f.risk
 local=f.local+.25*f.repair-risk
 # Excess specific vs vacuous evidence, with a squaring discount for correlated responses.
 useful=max(2*quality-1,0)**2
 regional=boost*useful*novel*spread
 before=local+regional*.25
 after=local[:,None]*np.array([.25,.25,.5,.75,.75,.75,1.])+regional[:,None]*np.array([0.,.25,.5,.5,.75,1.,1.5])
 return before,after
def plan(b,pilot,p,before,after,r,vc,nc,mode='plan',weight=1.,limit=None):
 # Shadow cost is determined before N. No N response is consulted to estimate the threshold.
 assert np.allclose(p.sum(1),1)
 price=np.sort(before[~pilot])[len(b.i)-vc] if vc>pilot.sum() else np.inf
 gain=(p*np.maximum(after-price,0)).sum(1)-np.maximum(before-price,0)
 nr=r+weight*np.where(pilot,0.,gain) if mode=='plan' else r
 n=buy(b,nr,nc)
 z=event_n(b,n)
 q=before.copy()
 if mode!='static':q[n]=after[n,z[n]]
 budget=vc if limit is None else min(vc,pilot.sum()+int(((q>limit)&~pilot).sum()))
 v=pilot|take(q,~pilot,b.tie,budget-pilot.sum())
 return 2*v+n
def program(ds):
 b,t,h,ref=load(ds)
 f=utility(initial(b),prior_stop(ds))
 pilot,quality=probe(b,f)
 p=nprior(ds)
 return b,t,h,ref,f,pilot,quality,p
