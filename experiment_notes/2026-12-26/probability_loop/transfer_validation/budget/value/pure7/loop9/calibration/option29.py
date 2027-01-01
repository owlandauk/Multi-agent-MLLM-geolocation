from plan29 import *
def price29(b,p):
    price=.5+.25*selector(b,p)['agree']
    c=(~b.spec[first_wave(b),7]).mean()
    width=max(c*(1-c),1.e-6)
    return price,width
def value29(b,p,skip,later,cost,width):
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    cont=(p*option(later-cost[:,None])).sum(1)-option(skip-cost)
    return .2*cont,np.column_stack([skip,later[b.i,obs(b)]])
def trial(b,words,p,q,now,n):
    yield 'current',q,now,n
    cost,width=price29(b,p)
    x=text29(b,words)
    future=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    prior=n[:,0]
    for key in ['dup','diverse','difference','near','regional','repeated','literal','mode']:
        w=x[key]
        for gain in [.25,-.25]:
            skip=prior*(1+gain*w)
            v,r=value29(b,p,skip,skip[:,None]*future,cost,width)
            yield (key,gain,'both'),now+v,now,r
            v,r=value29(b,p,prior,prior[:,None]*future,cost*(1+gain*w),width)
            yield (key,gain,'price'),now+v,now,r
if __name__=='__main__':assess29(trial)
