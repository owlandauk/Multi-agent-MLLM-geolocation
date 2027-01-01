"""Finite two-sensor POMDP. Hidden state is a static candidate location.
Each query is available at most once, in V then X order. The terminal action
is one of the initial sites. Conditional observations are site IDs or missing.
"""
import numpy as np

R = (1, 25, 200, 750, 2500)


def normalize(m):
    return m / np.maximum(m.sum(-1, keepdims=True), 1e-20)


def update(prior, likelihood, observation):
    """Return P(T|observation) and marginal likelihood per row."""
    i=np.arange(len(prior))
    joint=prior*likelihood[i,:,observation]
    p=joint.sum(1)
    return np.where((p>0)[:,None],normalize(joint),prior),p


def observed(distances, valid):
    """Quantize only revealed distances. 7 is the no-match outcome."""
    d=np.where(valid,distances,1.e6)
    return np.where(d.min(1)<=750,d.argmin(1),d.shape[1])


def backup(b,U,L):
    """Optimize one coordinate across all five thresholds after a query."""
    joint=b[:,:,None]*L
    stop=(U@b[:,:,None])[:,:,0]
    pay=U@joint
    return pay.max(1).sum(1)-stop.max(1),stop.argmax(1),pay.argmax(1)


class Horizon:
    def __init__(self,D,city,echo=True):
        assert D.shape[1:]==(7,7)
        ok=np.diagonal(D,axis1=1,axis2=2)<1e5
        ok[:,6]&=city
        self.empty=~ok.any(1)
        ok[self.empty,0]=True
        self.valid=ok
        # The two coordinate families carry equal prior mass when both exist.
        seven=normalize(ok*[2,1,1,0,0,0,2])
        eight=normalize(ok*[0,0,0,1,1,1,0])
        self.prior=normalize(seven+eight)
        self.U=sum((D<=r)*.2 for r in R)*ok[:,:,None]*ok[:,None,:]
        self.U[self.empty]=0
        K=sum(1/(1+(D/r)**2) for r in (200,750))*.5
        distinct=ok/np.maximum((D<=25).sum(2),1)
        def model(weights,rate):
            anchored=normalize(K*distinct[:,None,:])
            repeat=normalize(weights*ok)
            repeat=np.where(repeat.sum(1,keepdims=True)>0,repeat,self.prior)
            rel=rate if echo else 1.
            probs=rel*anchored+(1-rel)*repeat[:,None,:]
            return np.concatenate([probs*.9,np.full((*D.shape[:2],1),.1)],axis=2)
        self.V=model([1,1,1,0,0,0,4],.5)
        self.X=model([2,1,1,0,0,0,1],.75)

    def plan(self,price=0.):
        """Bellman difference of V vs skip-V, with a price for the following X.
        The shadow price relaxes the batch cap, which is enforced by ranking.
        """
        p=self.prior
        now,_,_=backup(p,self.U,self.X)
        joint=p[:,:,None]*self.V
        prob=joint.sum(1)
        no_x=(self.U@joint).max(1)
        after=np.einsum('nat,ntv,ntx->navx', self.U,joint,self.X,optimize=True)
        with_x=after.max(1).sum(2)-price*prob
        value=np.maximum(no_x,with_x).sum(1)
        skip=(self.U@p[:,:,None]).max(1)[:,0]+np.maximum(0,now-price)
        return value-skip,now

    def decide(self,dv,v):
        b,_=update(self.prior,self.V,observed(dv,self.valid))
        b=np.where(v[:,None],b,self.prior)
        q,k,action=backup(b,self.U,self.X)
        # Expected corrected and damaged thresholds marginalised over T and X.
        i=np.arange(len(b))
        U=self.U
        delta=U[i[:,None],action]-U[i,k][:,None,:]
        mass=b[:,:,None]*self.X
        fixed=(mass*delta.swapaxes(1,2).clip(0)).sum((1,2))
        harmed=(mass*(-delta.swapaxes(1,2)).clip(0)).sum((1,2))
        assert np.allclose(fixed-harmed,q)
        return q,k,action,fixed,harmed
