from envelope42 import *
def screen(ds,m):
 b,pos=source(ds); i=b.i
 base=pos[i,m]
 g=b.P[:,6]
 a=b.P[i,b.a]
 gap=geo(base,g)
 v=(m>=2)&b.spec[:,7]
 act=b.spec[:,6]&b.text[:,6]&~v
 den=geo(base[:,None],b.P[:,:6])
 d=(den<=750).sum(1)
 for name,other in [('g',g),('a',a),('b',b.P[:,0]),('n',pos[:,0])]:
  delta=geo(other,base)
  new=geo(other[:,None],b.P[:,:6])
  mask=act&(delta>25)
  for tag,group in [('small',mask&(delta<=200)),('mid',mask&(delta>200)&(delta<=750)),('cross',mask&(delta>750)&(delta<=2500)),('far',mask&(delta>2500))]:
   for k,x in [('all',i>=0),('dense',d>=3),('weak',d<3),('support',(new<=750).sum(1)>=d),('close',(new<=200).sum(1)>=1)]:
    yield (name,tag,k),group&x,other
if __name__=='__main__':
 result=[]
 for ds in sets:
  b,t,h,ref=load(ds); m=policy(ds)[0]['plan']
  old=h[m,b.i];result.append({k:((geo(x,b.gt)[:,None]<=RADII).astype(int)-old)[mask].sum(0) for k,mask,x in screen(ds,m)})
 for k in result[0]:
  y=np.stack([r[k] for r in result])
  if y[3].sum()>=6 or (y[:3].sum(1).min()>=-2 and y[:3].sum()>6):print(k,*y)
