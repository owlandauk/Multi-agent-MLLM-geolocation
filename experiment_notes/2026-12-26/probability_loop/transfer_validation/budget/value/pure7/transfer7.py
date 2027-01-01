from corroborate7 import *
def robust(s,sl=True,dst=True,mode='sl',radius=750):
    finish,m,f,mat,z=stats(s,sl,dst)
    D=s.D;i=s.i;old=finish(f)
    # Discount the geographic correction when a location has specific evidence.
    specific=s.text[i,old]&s.spec[i,old]
    strong=(D[i,old,:6]<=200).sum(1)>=2
    g=correction(s,radius,sl)
    if mode=='sl':
        a=np.where(specific,.25,np.where(strong,.5,1.))
        return finish(f+(mat*(np.exp(a[:,None]*g)-1)[:,None]).sum(2))
    kernel=(D<=2500).astype(float)
    kernel2=1/(1+(D/2500)**2)
    A=z[5].copy()
    A[:,9:]*=.5
    def support(w,k):
        evidence=np.sum(k*w[:,None],axis=2)
        return opinion(evidence,w.sum(1,keepdims=True),sl)
    x=A.copy();x[:,6:]=0
    y=A-x
    p=support(x,kernel);q=support(y,kernel)
    conflict=p[0]*q[1]+p[1]*q[0]
    score=combine(p,q,dst)
    if mode=='add':r=4*(score-.5)
    elif mode=='smooth':r=4*(combine(support(x,kernel2),support(y,kernel2),dst)-.5)
    elif mode=='joint':r=4*(score-.5)-2*conflict
    elif mode=='discount':r=-conflict*z[3]*4
    elif mode=='slgate':r=(mat*(np.exp(g)-1)[:,None]).sum(2)*np.minimum(1,4*conflict)
    elif mode=='prior':r=(mat*(np.exp(g)-1)[:,None]).sum(2)
    elif mode=='odds':r=2*np.log((score+.1)/(.1+1-score))
    elif mode=='weak':r=-.5*mat[:,:,7]*(~s.text[:,7,None])
    elif mode=='reliability':r=-.5*mat[:,:,7]*(~s.text[:,7,None])*(1-conflict)
    new=finish(f+r)
    return old,new,specific,strong,conflict

def compare7(s):
    out={}
    for mode in ('sl','add','smooth','joint','discount','slgate','prior','odds','weak','reliability'):
        z=robust(s,mode=mode)
        if mode=='sl':
            out[mode]=z;continue
        old,k,spec,strong,conflict=z
        out[mode]=k
        out[mode+'guard']=np.where(spec,old,k)
    return out
if __name__=='__main__':screen(compare7)
