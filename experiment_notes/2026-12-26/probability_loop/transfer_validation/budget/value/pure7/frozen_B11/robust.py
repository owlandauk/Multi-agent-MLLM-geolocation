"""Sensitivity to shared errors. A repeated name and the original geocode
carry less independent support for an inter-region correction."""
from experiment import *
from evidence7 import popularity,combine,opinion

def select(s,sl=1,dst=1,option='repeat'):
    z=layers(s)
    m,h,ex,country,fine,w,src,reg=z
    p,q,e=estimates(s,z,sl,dst)
    i,D,a,k=s.i,s.D,s.a,s.k
    near=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    rep=(D[:,9:,9:]<=200).sum(2)
    dup=near|(rep>1)
    def discount(mask):
        wr=w.copy()
        wr[:,9:]*=1-.5*np.asarray(mask,dtype=float)
        return (src*wr[:,None]).sum(2),(reg*wr[:,None]).sum(2)
    mm,rr=discount(near)
    vm,vh=discount(rep>1)
    both,bh=discount(dup)
    mid=m+h+2*p+q
    normal=m+2*h+4*country
    far=mm+2*rr+4*country
    val=vm+vh+2*p+q
    y={}
    for tag,x,y1 in [('near',mid,far),('repeat',val,far),('any',val,both+2*bh+4*country),
                ('dual',val,vm+2*vh+4*country),('raw',mid,normal)]:
        pick=resolve(s,z,x,y1,local=True)
        y[tag]=pick
    def adjust(pick):
        d=D[i,a,pick]
        better=(D[i,a,:6]<=750).sum(1)>(D[i,pick,:6]<=750).sum(1)
        weak=~s.spec[i,pick]&better
        stronger=(m[i,a]>m[i,pick])
        return {'direct':weak,'mass':stronger,'ag':weak|stronger,
            'lost':weak&(ex[i,pick]<=ex[i,a]+1),
            'clip':(d<2500)&(m[i,a]>.75*m[i,pick])&better,
            'below':weak&(d<=750),
            'country':weak&(s.cc[i,a]==s.cc[i,pick])}
    for key in ['repeat','any']:
        k=y[key]
        for tag,test in adjust(k).items():
            y[key+tag]=np.where(test&(D[i,a,k]>200)&(D[i,a,k]<=2500),a,k)
    return y
if __name__=='__main__':disp(gains(select))
