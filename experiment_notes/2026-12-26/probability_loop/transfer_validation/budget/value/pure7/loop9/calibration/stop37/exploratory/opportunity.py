from costcheck import *
def local_value(x,f,s):
 g,D,l,c=signals(x)
 precise,city,region,near,wide=l
 gap=1/(1+(g/750)**2)
 # Mid-scale uncertainty: a coherent regional mode without a stable city prediction.
 width=near-city
 cross=region-city
 return {'same':0.,'regional':width,'middle':cross,'resolve':width*gap,'verify':cross*gap,
         'diffuse':1-precise,'agreed':gap*width*(.5+.5*c),'partial':(1-region)*near,
         'protect':-precise,'balance':gap*(1-city),'estimate':np.minimum(near,gap)*(1-city)}
def curve(ds):
 b,t,h,ref,f,pilot,quality,p=program(ds)
 be,af=stage(b,f,pilot,p)
 for k,x in local_value(initial(b),f,quality).items():
  for a in ([0] if k=='same' else [.05,.1,.15]):
   q=stop(b,pilot,p,be+a*x,af+np.asarray(a*x).reshape(-1,1),f.n0,.175,.65)
   y=h[q,b.i]
   simple=h[match(b,f,q),b.i]
   yield (k,a),np.array([(y-simple).sum(0),(y-ref['full']).sum(0)]),cost(q)
if __name__=='__main__':
 for blocks in zip(*map(curve,sets)):
  key=blocks[0][0];delta=np.stack([r[1] for r in blocks])
  d=delta[:3,0]
  print(key,'min',np.min(d,1),'wins',(d>0).sum(),'totals',d.sum(1),'cost',np.round([r[2] for r in blocks[:3]],1))
