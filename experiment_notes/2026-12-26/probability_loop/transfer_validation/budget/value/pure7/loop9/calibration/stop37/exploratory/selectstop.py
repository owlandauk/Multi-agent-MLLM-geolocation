from costcheck import *
def predict(ds,alpha=.15,mix=.5,price=.175,penalty=.65,boost=1.):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 be,af=stage(b,f,pilot,p,boost,mix)
 precise=signals(initial(b))[2][0]
 be=be-alpha*precise
 af=af-alpha*precise[:,None]
 q=stop(b,pilot,p,be,af,f.n0,price,penalty)
 v,n=sum(q>=2),sum(q%2)
 masks={'stop':q,'myopic':plan(b,pilot,p,be,af,f.n0,v,n,'myopic'),
        'static':plan(b,pilot,p,be,af,f.n0,v,n,'static'),
        'simple':match(b,f,q),'tight':match(b,f,q,f.loc)}
 with np.load(F37/ds/'arms.npz') as z:masks['full']=routes(b,z['q111'],z['n111'])
 y={k:h[m,b.i] for k,m in masks.items()}
 y.update(five=ref['five'],eight=ref['eight'],previous=ref['simple'],base=h[0])
 return b,t,h,masks,y
if __name__=='__main__':
 for mix in [.5,1.]:
  for alpha in [.15,1/6,.2]:
   print(mix,alpha)
   for ds in sets:
    b,t,h,masks,y=predict(ds,alpha,mix)
    print(ds,round(cost(masks['stop']),2),*(str((y['stop']-y[k]).sum(0)) for k in ['simple','myopic','tight']), '8min',np.min((y['stop']-y['eight']).sum(0)))
