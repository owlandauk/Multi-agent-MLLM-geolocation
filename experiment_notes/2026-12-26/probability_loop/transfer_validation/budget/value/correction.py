"""Finite conditional rollouts for the fixed 32B resolver. No outcome labels."""
import numpy as np
from value32 import projected
from adv_model import normalize
from correlated_routing import agreement


def prepare(D,a,city,specific,street):
    valid,stop,action=projected(D,a,city,specific,street)
    i=np.arange(len(a))
    pre=valid.copy()
    pre[:,7]=False
    B,Q,K,home,cross=agreement(D,pre)
    mu=normalize(B+Q)
    # Condition on V once. Repeating a city has a less informative channel.
    similarity=K[:,:,7]
    repeated=(B*similarity).sum(1)
    # An additional site from an acquired, valid hierarchy observation competes
    # with the already visible sites. Keep its influence small on repeated V.
    lv=.5+.5*similarity
    unknown=np.zeros_like(mu)
    unknown[:,7]=1
    supported=np.where(specific,1-repeated,0.)
    posterior=normalize(mu*np.where(specific[:,None],lv,1.)+supported[:,None]*unknown*.25)
    sites=valid/np.maximum((D<=25).sum(2),1)
    echo=normalize(B*(1+home-cross))
    echo=np.where(echo.sum(1,keepdims=True)>0,echo,mu)
    signal=normalize(K*sites[:,None,:])
    # Agreement of two independent proposal families is an observable proxy
    # for the mass covered by the discrete approximation.
    confidence=(B*cross).sum(1)
    return dict(valid=valid,s=stop,w=action,pre=mu,post=posterior,signal=signal,
                echo=echo,alpha=(.5*(1+cross-home)).clip(0,1),confidence=confidence,
                B=B,Q=Q)


def payoff(D,s,w,spread=200):
    i=np.arange(len(s))
    plus=np.zeros_like(D);minus=np.zeros_like(D)
    for r in (1,25,200,750,2500):
        U=1/(1+(D/r)**2+(spread/r)**2)
        delta=(U[i[:,None],w]-U[i,s][:,None,:]).swapaxes(1,2)
        plus+=delta.clip(0)
        minus+=(-delta).clip(0)
    return plus,minus


def forecast(z,rewards,alpha=None,coverage=None,belief=None):
    if alpha is None:alpha=z['alpha']
    if coverage is None:coverage=(1+z['confidence'])/2
    if belief is None:belief=z['post']
    L=alpha[:,:,None]*z['signal']+(1-alpha[:,:,None])*z['echo'][:,None,:]
    # The unrepresented branch is conservatively assigned zero marginal gain.
    p=(coverage[:,None]*belief)[:,:,None]*L
    fix,loss=[(p*m).sum((1,2)) for m in rewards]
    return np.column_stack((fix,loss))
