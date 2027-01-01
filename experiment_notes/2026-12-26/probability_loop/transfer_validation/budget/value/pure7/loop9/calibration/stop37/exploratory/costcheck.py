from horizon import *
def evaluation(ds,price=.175,mix=1.,boost=1.,charge=.65):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 be,af=stage(b,f,pilot,p,boost,mix)
 q=stop(b,pilot,p,be,af,f.n0,price,charge)
 v,n=sum(q>=2),sum(q%2)
 masks={'stop':q,'myopic':plan(b,pilot,p,be,af,f.n0,v,n,'myopic'),
        'static':plan(b,pilot,p,be,af,f.n0,v,n,'static'),
        'simple':match(b,f,q),'tight':match(b,f,q,f.loc)}
 with np.load(F37/ds/'arms.npz') as z:masks['full']=routes(b,z['q111'],z['n111'])
 y={k:h[m,b.i] for k,m in masks.items()}
 y.update(five=ref['five'],eight=ref['eight'],previous=ref['simple'],base=h[0])
 return b,t,h,masks,y
if __name__=='__main__':
 for ds in sets:
  b,t,h,masks,y=evaluation(ds)
  q=masks['stop']
  print(ds,len(b.i),np.bincount(q),cost(q),1-cost(q)/cost(masks['full']))
  for k in ['five','eight','full','simple','myopic','tight','static']:
   print(k,(y['stop']-y[k]).sum(0))
  for k in ['full','simple','stop']:
   r=y[k]-y['base']
   print(k,(r>0).sum(),(r<0).sum(),(r<0).any(1).sum(),(r>0).any(1).sum())
