from paired16 import *
def levels(b,p,u,q,now,n):
    out={'base':(q,now,n)}
    z=obs(b);i=b.i
    prob=selector(b,p)['agree']
    prior=n[:,0]
    price=.5+.25*prob
    # Conditional on the purchasing threshold, the option is more valuable
    # when the response changes which side of the threshold N lands on.
    threshold=np.partition(now,len(now)-b.vlim)[len(now)-b.vlim]
    uncertainty=(1.-(p**2).sum(1))
    posterior=(p*u[:,:,3]).sum(1)
    g=b.D[i,b.a,6]
    for reliable in [1.,.75]:
        weight=np.array([1.,1.,.25,.5,.5,reliable,reliable,1.])
        later=prior[:,None]*weight
        cont=(p*np.maximum(later-price[:,None],0)).sum(1)-np.maximum(prior-price,0)
        ranks=np.column_stack([prior,later[i,z]])
        for key,w in [('change',posterior),('uncertainty',uncertainty),('resolution',p[:,2:5].sum(1)),('support',1.-p[:,0]),('unseen',p[:,:2].sum(1)),('near',g<2500),('margin',np.exp(-abs(now-threshold)/.05))]:
            for alpha in [.5,1.]:
                for sign in [1.,-1.]:
                    scale=.2*(1+sign*alpha*w)
                    out[key,alpha,sign,reliable]=now+scale*cont,now,ranks
    return out
if __name__=='__main__':summary16(evaluate16(levels))
