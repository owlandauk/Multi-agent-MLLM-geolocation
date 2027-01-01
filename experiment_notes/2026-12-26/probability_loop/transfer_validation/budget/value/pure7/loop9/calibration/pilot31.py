from retrieve31 import *
from option29 import *
def posterior31(b,words,p):
    mask=first_wave(b)
    v=obs(b)[mask]
    z=np.zeros_like(p)
    z[mask]=np.eye(8)[v]
    empty=np.zeros_like(mask);s=visible(b,empty,empty)
    mat=features31(b,s,words)
    near,sim=nearest31(mat,mask)
    wt=sim**4
    count=(wt[:,None]@z[near])[:,0]
    predicted=(wt[:,None]@p[near])[:,0]
    return count,predicted
def posterior_variants(p,count,predicted):
    for alpha in [8,32]:
        post=(count+alpha*p)/(count.sum(1,keepdims=True)+alpha)
        yield ('absolute',alpha),post
        r=(count+alpha*.125)/(predicted+alpha*.125)
        z=p*r
        yield ('relative',alpha),z/z.sum(1,keepdims=True)
def plans31(b,words,p,q,now,n):
    price,width=price29(b,p)
    c,e=posterior31(b,words,p)
    x=n[:,0]
    pilot=first_wave(b)
    hold=~pilot&take(q,b.i>=0,b.tie,b.vlim)
    answer=obs(b)[hold]
    def loss(y):
        return np.array([-np.log(y[hold][np.arange(len(answer)),answer].clip(1.e-9)).mean(),((y[hold]-np.eye(8)[answer])**2).sum(1).mean()])
    nominal=x[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    for key,prior in posterior_variants(p,c,e):
        h,_=value29(b,prior,x,nominal,price,width)
        if len(p)>2000: print(len(p),key,np.round((loss(prior)-loss(p))*1000,2))
        yield (*key,'cont'),now+h,now,n
        delta=.2*((prior-p)*nominal).sum(1)
        yield (*key,'check'),now+h+delta,now+delta,n
        diff=.05*(np.sum(p**2,1)-np.sum(prior**2,1))
        yield (*key,'gini'),now+h+diff,now+diff,n
if __name__=='__main__':assess29(plans31)
