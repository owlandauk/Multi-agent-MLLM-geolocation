"""Empirical Bellman with a separate control for any contribution of the priors."""
from focus import *

def mix(b,p,kind,rate,price=.01):
    # Value units are expected threshold changes per image. Keep X responses
    # already represented in the existing heuristic separate from discoveries.
    a,c,v=utility(b,kind)
    before=np.where(b.eligible[:,0],(p*a).sum(1)*rate,0)
    after=c*rate
    q,now=bellman(p,before,v*rate,after,price)
    return q,now

def test_mix(b):
    base=b.ranks[:,:,0]
    pl=upfront(b)
    p=calibrate_v(b,pl,grouped=False)
    y={'dv':evaluate(b,b.vscore,base)}
    # Alternative utility priors on an X or V which otherwise has no value
    # in the closed-set approximation.
    novel=utility(b,'new')
    signed=utility(b,'signed')
    for key in ('new','signed','refine','opportunity'):
        a,c,v=utility(b,key)
        g=(p*a).sum(1)*b.eligible[:,0]
        u=(p*v).sum(1)
        for rate in (.2,1.):
            r=rate if key=='signed' else rate*.25
            x=b.ranks[:,0,0]
            for tag,skip,see,price in [
                ('base',x+g*r,x[:,None]+c*r,.3),
                ('unseen',g*r,c*r,.01),
                ('adopt',g*x*r,c*x[:,None]*r,.01)]:
                q,now=bellman(p,skip*b.eligible[:,0],v*r,see,price)
                f=q-now
                if tag=='base':f*=.1
                y[key+tag+str(rate)]=evaluate(b,100*pl+b.vscore+f,base)
            y[key+'my'+str(rate)]=evaluate(b,100*pl+b.vscore+u*r,base)
    return y
if __name__=='__main__':display(sweep(test_mix))
