from transfer42 import *
def robust_c(ds,seed=None,eps=.1,shared=.5,shrink=.5,sl=True,dst=True,
             name=1.,hierarchy=0.,scale=1.,price=0.,method='advantage',revisit=0.,stress=0.):
 b=source(ds)[0];c=stack(ds,seed,eps,shared,shrink,sl,dst,stress)
 f=alias(initial(b))['swing']/2
 c=adjust(c,.01*name*f,[1],'N')
 c=adjust(c,.01*hierarchy*f,[2],'V')
 if revisit:
  # Extra hierarchy value only if the bought names do not identify a majority.
  # V-first branch takes the corresponding conditional expectation over N.
  delta=revisit*.01*f[:,None]*np.array([-1.,-1.,-1.,-.5,.5,.5,1.,0.])
  c.tables.later[1]+=delta
  w=world42(ds)
  joint=w.law[...,0]
  posterior=joint/joint.sum(1,keepdims=True).clip(1.e-12)
  c.tables.later[2]+=np.einsum('ijk,ij->ik',posterior[w.index],delta)
 return reprice(c,price*prices42(ds,c),scale,method,eps)

def test(ds,**kwargs):
 c=robust_c(ds,**kwargs)
 a,o=allocate(ds,c);y=score(ds,a)
 return np.stack([(y['plan']-y[k]).sum(0) for k in ['myopic','simple','tight','eight','full']])
if __name__=='__main__':
 for name,hierarchy in [(1,0),(1,-.5),(.5,0)]:
  for revisit in [0,.5,-.5]:
   for price in [0,.5]:
    z=np.stack([test(ds,name=name,hierarchy=hierarchy,revisit=revisit,price=price) for ds in sets])
    print(name,hierarchy,revisit,price,'my',z[:,0].sum(1),'s',z[:3,1].sum(1),'t',z[:3,2].sum(1),'d',z[3,3],flush=True)
