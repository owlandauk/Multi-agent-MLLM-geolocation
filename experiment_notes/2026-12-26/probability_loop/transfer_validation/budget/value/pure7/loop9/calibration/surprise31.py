from pilot31 import *
def surprise31(b,words,p,q,now,n):
    price,width=price29(b,p)
    c,e=posterior31(b,words,p)
    prior=dict(posterior_variants(p,c,e))['relative',8]
    x=n[:,0]
    nominal=x[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    z=obs(b)
    interaction=prior-p
    odds=interaction/(prior+p).clip(1.e-5)
    for name,w in [('delta',interaction),('odds',odds),('surprise',prior-(prior**2).sum(1,keepdims=True)),
                   ('spread',1-(prior**2).sum(1,keepdims=True)),('fresh',interaction*np.array([0,0,0,0,0,1,1,1]))]:
        for gain in [.25,-.25,.5,-.5]:
            later=nominal*(1+gain*w)
            v,r=value29(b,prior,x,later,price,width)
            yield (name,gain),now+v,now,r
if __name__=='__main__':assess29(surprise31)
