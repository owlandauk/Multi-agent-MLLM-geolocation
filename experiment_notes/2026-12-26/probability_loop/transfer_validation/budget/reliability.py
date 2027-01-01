"""Only supplied observations enter the post-verification reliability test."""
import numpy as np

def accept32(ds,dk,dx,dsk,has_v,mode='joint'):
    # Columns 0:3 are Qwen2.5 direct coordinates, 3:6 Qwen3,
    # 6 and 7 the optional city and hierarchical records, 8 the acquired verifier.
    # Return +1 for X, -1 for retaining the stop point and 0 for normal resolution.
    def counts(d,r):
        return (d[:,:3]<=r).sum(-1),(d[:,3:6]<=r).sum(-1)
    def overlap(r):
        old7,old3=counts(ds,r)
        x7,x3=counts(dx,r)
        return old7,old3,x7,x3
    a,q,u,v=overlap(2500)
    joint=(a>0)&(q>0)
    both=(u>0)&(v>0)
    isolated=(dx[:,6]>2500)&(~has_v|(dx[:,7]>2500))
    valid=dx[:,8]<1.e5
    change=(dsk>200)&(ds[:,8]>200)
    positive=both&(u+v>a+q)&(dk[:,8]>200)
    negative=joint&~both&change
    if mode=='none':return np.zeros(len(a),int)
    if mode=='strict':negative&=(a+q>u+v)
    if mode=='lone':negative&=(u==0)&isolated
    if mode=='joint':negative&=isolated
    if mode=='loss':negative&=(u+v<a+q)&isolated
    if mode=='negative':positive=np.zeros(len(a),bool)
    if mode=='positive':negative=np.zeros(len(a),bool)
    if mode=='strong':positive&=(v>=q)&(u>=a)
    if mode.startswith('regional'):
        a1,q1,u1,v1=overlap(750)
        lone=(u1==0)&(v1>0)&(dx[:,6]>750)&(~has_v|(dx[:,7]>750))
        negative=change&joint&lone
        if mode=='regional_loss':negative&=(a1+q1>u1+v1)
        if mode=='regional_consensus':negative&=joint&(a+q>=4)
    if mode=='multiscale':
        a1,q1,u1,v1=overlap(750)
        negative=change&joint&(((u==0)&isolated)|((u1+v1<a1+q1)&(u1==0)&(v1>0)&(dx[:,6]>750)&(~has_v|(dx[:,7]>750))))
    return np.where(valid,np.where(positive,1,np.where(negative,-1,0)),0)
