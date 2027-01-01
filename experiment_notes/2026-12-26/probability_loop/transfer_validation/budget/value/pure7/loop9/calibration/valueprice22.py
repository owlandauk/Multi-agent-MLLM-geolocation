from robust22 import *
def expect(p,prior,price,spread):
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    def pos(x):return (np.maximum(x+spread,0)**2-np.maximum(x-spread,0)**2)/(4*spread)
    return (p*pos(later-price[:,None])).sum(1)-pos(prior-price)
def series2(b,p,q,now,n):
    out={'base':(q,now,n)}
    prior=n[:,0]
    price=.5+.25*selector(b,p)['agree']
    for spread in (.125,.25,.5):
        val=expect(p,prior,price,spread)
        for tag,w in [('flat',1.),('specific',1.-p[:,0]),('informative',p[:,2:].sum(1)),('coarse',p[:,:2].sum(1)),('averaged',.5)]:
            out[spread,tag]=now+.2*w*val,now,n
    return out
if __name__=='__main__':
    for key,a in study(series2).items():print(key,a[:,:5].sum(1),a[:,5],a[-1,:5])
