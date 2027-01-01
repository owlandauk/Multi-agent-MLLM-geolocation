from experiment import *
from evidence7 import popularity,opinion,combine

def selective(s):
    z=layers(s)
    m,h,ex,country,fine,w,src,reg=z
    p,q,e=estimates(s,z,1,1)
    i,D,a,k=s.i,s.D,s.a,s.k
    n=s.ok[:,9:]
    # Discount information in correlated name samples that repeat a location
    # already provided by the single geocode or by the hierarchy.
    agree=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    repeated=(D[:,9:,9:]<=200).sum(2)
    vague=~s.spec[:,9:]
    kept=(D[:,9:,:6]<=750).any(2)
    freq=popularity(s.cc)
    source=(D[:,9:,6]<=750)&(~s.spec[:,6,None])
    ids=dict(uniform=1.,near=agree,rare=~agree,rep=(repeated>=2),vague=vague,sharp=~vague,
        noC=~kept,seen=kept,pop=(freq[:,9:]>0.25),novel=(freq[:,9:]<=.25),country=source,
        solitary=(repeated<=1))
    out={'base':terminal(s,'oploc')}
    for tag,mask in ids.items():
        wr=w.copy()
        wr[:,9:]*=1-.5*np.asarray(mask,dtype=float)
        mm=(src*wr[:,None]).sum(2)
        hh=(reg*wr[:,None]).sum(2)
        far=mm+2*hh+4*country
        mid=mm+hh+2*p+q
        for key,x,y in [('M',mid,m+2*h+4*country),('F',m+h+2*p+q,far)]:
            out[tag+key]=resolve(s,z,x,y,local=True)
    return out
if __name__=='__main__':
    y=gains(selective)
    disp({k:v-y['base'] for k,v in y.items()})
