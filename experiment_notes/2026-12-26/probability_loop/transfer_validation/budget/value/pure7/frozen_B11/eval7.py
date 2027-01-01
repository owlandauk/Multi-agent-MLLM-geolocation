from spatial import *
from evidence7 import layers,estimates,resolve

def exp(s):
    z=layers(s)
    m,h,ex,c,fine,*_=z
    out={}
    out['geom']=resolve(s,z,m+h,m+2*h+4*c)
    out['local']=resolve(s,z,m+h,m+2*h+4*c,local=True)
    for sl in (0,1):
        for dst in (0,1):
            t=str(sl)+str(dst)
            p,q,e=estimates(s,z,sl,dst)
            for tag,mid,far in [('add',m+h+2*p+q,m+2*h+4*c+2*(p+q)),
                ('regional',m+h+q+e,m+2*h+4*c+3*(q+e)),
                ('local',m+h+4*p,m+2*h+4*c+2*p),('only',2*p+q,p+q+.25*c),
                ('wide',m+h,m+2*h+4*c+4*e), ('mid',m+h+2*p+q,m+2*h+4*c)]:
                out[tag+t]=resolve(s,z,mid,far)
    return out
if __name__=='__main__':disp(gains(exp))
