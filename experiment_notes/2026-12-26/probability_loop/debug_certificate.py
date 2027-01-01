from certify import *
s=init(Reader().split('yfcc4k'))
for args in (([B],C[1:],True,True,True),([B],C[1:],False,True,True),(C,Q,True,True,False),(C,Q,False,True,False),(C,Q,False,False,False),(C+[Q0],Q,False,False,False)):
 start,extra,use_x,city,vanilla=args
 a=medfast(s,start+extra)
 full=s.original(a,x=use_x) if vanilla else scale(s,a,x=use_x,rule='city' if city else 'off',fine=500)
 for i in range(len(extra)):
    known=start+extra[:i]
    with np.errstate(invalid='ignore'):
        v=decide(s,known,len(extra)-i,use_x,city,vanilla)
        z=intervals(s,known,len(extra)-i,[V,G,X,s.M])
    bad=np.where((v!=-1)&(v!=full))[0]
    if len(bad):
        j=bad[0];print(args,i,'bad',len(bad),'row',j,'valid',s.ok[j,known],v[j],full[j],a[j])
        for k,(lo,hi) in z.items():
            col=s.M[j] if k=='M' else k
            print(k,*np.round([lo[j],s.D[j,a[j],col],hi[j]],3))
        print(s.D[j,a[j],known],s.src[j,[V,G]],s.support[j],s.mcity[j])
        break
