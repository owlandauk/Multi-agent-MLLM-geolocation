from revise import *
def stage(b,f,pilot,p,boost=1.,mix=.5):
 be,af=parameters(b,f,pilot,boost)
 # V-alone may collect the same evidence as an N+V response; marginalize that component.
 return (1-mix)*be+mix*(p*af).sum(1),af
def evaluate(ds):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 for mix in [0,.5,1.]:
  be,af=stage(b,f,pilot,p,1.,mix)
  for price in [.175,.20,.225]:
   for wt in [.25,1.]:
    q=stop(b,pilot,p,be,af,f.n0,price,.65,weight=wt)
    y=h[q,b.i]
    v,n=sum(q>=2),sum(q%2)
    my=plan(b,pilot,p,be,af,f.n0,v,n,'myopic')
    yield (mix,price,wt),q,y-h[match(b,f,q),b.i],y-h[my,b.i],y-ref['eight'],y-h[0]
if __name__=='__main__':
 data=[list(evaluate(ds)) for ds in sets]
 for items in zip(*data):
  key=items[0][0]
  print(key,'simple',*[int(u[2].sum()) for u in items],'min',*[int(u[2].sum(0).min()) for u in items],'my',*[int(u[3].sum()) for u in items],'8',*[int(u[4][:,4].sum()) for u in items])
