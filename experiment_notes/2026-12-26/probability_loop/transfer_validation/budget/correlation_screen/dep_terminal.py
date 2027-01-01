"""One shared prediction. Arguments are a masked distance matrix and paid flags."""
import numpy as np

def visible(D, v, x):
    E=D.copy()
    for col,mask in [(7,v),(8,x)]:
        E[~mask,col,:]=1e6
        E[~mask,:,col]=1e6
    return E

def alternatives(D,a,k,city,specific):
    i=np.arange(len(a))
    valid=D.diagonal(axis1=1,axis2=2)<1e5
    support=np.stack([(D<=r) for r in (200,750,2500)],axis=-1)
    A=support[:,:,:3].sum(2)
    B=support[:,:,3:6].sum(2)
    G=support[:,:,6]*city[:,None,None]
    V=support[:,:,7]*specific[:,None,None]
    X=support[:,:,8]
    N=support[:,:,9:].sum(2)/5.
    Y=G*1.+V+N
    mask=valid.copy()
    mask[:,9:]=False
    mask[:,6]&=city
    mask[:,7]&=specific
    # Candidate requiring support from both direct proposal families.
    orig=D[i,k]
    m=mask&(A[:,:,2]>0)&(B[:,:,2]>0)
    choices={}
    for name,q in [('count',A+B),('other',.5*A+B),('both',A+B+Y+X),
                   ('discount',(A+Y+X)*.5+B),('root',np.sqrt(A+Y+X)+np.sqrt(B)),
                   ('coverage',np.minimum(A+Y+X,2)+np.minimum(B,2)),
                   ('geo',A+B+.5*Y+.5*X)]:
        for j,r in enumerate([2500,750,200]):
            gap=q[:,:,2]-q[i,k,2][:,None]
            change=orig>r
            val=q[:,:,2].astype(float)+.001*(q[:,:,1]+q[:,:,0])
            best=np.where(m&change,val,-1e5).argmax(1)
            for threshold in (0,1,2):
                use=m[i,best]&change[i,best]&(gap[i,best]>threshold)
                choices[name+str(r)+'_'+str(threshold)]=np.where(use,best,k)
        for tag,w in [('even',[1.,1.,1.]),('broad',[.25,.5,1.]),('stop',[.1,.1,1.])]:
            val=q@w
            best=np.where(m,val,-1e5).argmax(1)
            for h in (0,1,2):
                use=m[i,best]&(orig[i,best]>200)&(val[i,best]>val[i,k]+h)&(q[i,best,2]>q[i,k,2])
                choices[name+tag+str(h)]=np.where(use,best,k)
    return choices
