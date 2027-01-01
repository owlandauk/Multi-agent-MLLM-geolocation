from emission25 import *
from duplicate17 import bygroup
def bank25(b,p):
    first=first_wave(b)
    ans=np.eye(8)[obs(b)[first]]
    parts=bins25(b)
    geo=adjust25(p,parts['geo'],first,ans)
    area=adjust25(p,parts['internal'],first,ans)
    return {'geo':geo,'med':area,'both':.5*(geo+area)}
def expected25(b,prior,price,p):
    later=prior[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    c=(~b.spec[first_wave(b),7]).mean()
    width=max(c*(1-c),1.e-6)
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    return (p*option(later-price[:,None])).sum(1)-option(prior-price)
def generate(b,p,u):
    q,now,n=route22(b,p,u)
    yield 'current',q,now,n
    price=.5+.25*selector(b,p)['agree']
    for key,prior in bank25(b,p).items():
        correct=expected25(b,n[:,0],price,prior)
        alt=.5+.25*selector(b,prior)['agree']
        altvalue=expected25(b,n[:,0],alt,prior)
        for tag,w in [('fixed',correct),('calibrated',altvalue),('robust',np.minimum(correct,altvalue)),('average',.5*(correct+altvalue))]:
            yield (key,tag),now+.2*w,now,n
def results(fn):
    data=[]
    for ds in DEV:
        src=cohort7(ds)
        b,s,k,t,m=current24(ds)
        p,u,_=forecast(ds)
        post=updated(src,p)
        i=b.i
        def value(mask):return b.hit[i,t[mask,i]]
        old=value(m)
        simple=immediate(src,True,True)+5*first_wave(src)
        row={}
        for key,q,now,n in fn(src,post,u):
            mask=routes(src,q,n)
            full=value(mask)
            row[key]=np.r_[(full-old).sum(0),(full-value(routes(src,now,n))).sum(),(full-value(routes(src,simple,n))).sum(),(m!=mask).sum()]
        data.append(row)
    for k in data[0]:
        a=np.stack([r[k] for r in data])
        print(k,a[:,:5].sum(1),a[:,5],a[:,6],a[-1,:5])
if __name__=='__main__':results(generate)
