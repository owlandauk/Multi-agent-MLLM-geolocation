from potential32 import *
from option29 import price29,value29
def project(b,p,q,now,n,shift,mode):
    cost,width=price29(b,p)
    x=n[:,0]
    later=x[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    d=np.minimum(shift,0)
    # Learn-free correction estimated on V without N. If N is purchased
    # after V, partially or fully remove the penalty for no-N outcomes.
    if mode=='fixed':
        return q+.2*d,now+.2*d,n
    if mode=='full' or mode=='partial':
        v,r=value29(b,p,x,later-(1. if mode=='full' else .5)*d[:,None],cost,width)
        return now+.2*d+v,now+.2*d,r
    prob=np.clip((later-cost[:,None]+width)/(2*width),0,1)
    if mode=='smooth':prob=1/(1+np.exp((cost[:,None]-later)/.1))
    if mode=='skip':prob=(x>cost)[:,None]
    if mode=='equiv':prob=(x>=.5)[:,None]
    joint=(p*prob).sum(1)
    if mode=='protect':joint=1.*(joint>.5)
    if mode=='exclusive':joint=1.*(joint>0)
    v=.2*d*(1-joint)
    return q+v,now+.2*d,n
def generate(b,x,p,q,now,n):
    shift=x[:,7]-x[:,4]
    for mode in ('fixed','full','partial','mean','protect','exclusive','smooth','skip','equiv'):
        yield mode,*project(b,p,q,now,n,shift,mode)
if __name__=='__main__':
    y=test32(generate)
    for k,v in y.items():print(k,v[:3,6:].ravel())
