from plan7 import *
def check(b,d):
    _,g=np.unique(b.group,return_inverse=True)
    ng=g.max()+1
    w=np.zeros((ng,5))
    np.add.at(w,g,d)
    return d.sum(0),np.round((d.sum(0)/(np.linalg.norm(w,axis=0)+1e-6)),2)

def test(b,sl,dst):
    s=view(b,take(b.q[2*sl+dst],b.i>=0,b.tie,b.vlim))
    z=layers(s)
    m,h,ex,c,fine,*_=z
    p,q,e=estimates(s,z,sl,dst)
    mid=m+h+2*p+q
    far=m+2*h+4*c
    y={}
    for cut in [.75,1,1.25,1.5]:
        for shift in [0,.5,1.]:
            for loc in [True,False]:
                key=(cut,shift,loc)
                k=resolve(s,z,mid,far+shift*(ex+e),cut=cut,local=loc)
                y[key]=b.hit[b.i,k]
    return y
if __name__=='__main__':
    for name in DEV:
        b=load7(name)
        runs=test(b,1,1)
        for key,d in runs.items():
            if key[0]!=1. or not key[2]:continue
            print(name,key,'vs old',(d-b.ref).sum(0),'vs better',check(b,d-b.seven)[1][2],check(b,d-b.med)[1][3:])
