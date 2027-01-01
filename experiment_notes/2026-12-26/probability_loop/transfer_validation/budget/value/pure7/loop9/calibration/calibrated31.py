from pilot31 import *
def raw31(b,words,p):
    c,e=posterior31(b,words,p)
    return dict(posterior_variants(p,c,e))['relative',8]
def routes31(b,words,p,q,now,n):
    price,width=price29(b,p)
    prior=raw31(b,words,p)
    x=n[:,0]
    nominal=x[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    shift=(prior-p)/(prior+p).clip(1.e-5)
    for name,w in [('odds',shift),('conservative',np.maximum(shift,0)),('unlikely',np.minimum(shift,0)),('replicate',shift*np.array([0,1,1,1,1,1,0,0]))]:
        for gain in [0.,.125,.25,.375]:
            later=nominal*(1-gain*w)
            v,r=value29(b,prior,x,later,price,width)
            yield (name,gain),now+v,now,r
if __name__=='__main__':
    y=assess29(routes31)
    for name,k in [('odds',.25),('odds',0.),('conservative',.25),('unlikely',.25)]:
        print(name,k,y[name,k][:3,6:].ravel())
