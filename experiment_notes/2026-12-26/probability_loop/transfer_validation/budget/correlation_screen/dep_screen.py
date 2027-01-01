from dep_score import *
from dep_cover import candidates
def run(b):
    h=b.hit;i=b.i
    x=old(b)['gain_inactive']
    k=np.where(x,b.k,b.s)
    masks=candidates(visible(b.D,b.v,x),k,b.city,b.v&b.specific)
    return {name:(h[i,t]-h[i,k]).sum(0) for name,t in masks.items()}
if __name__=='__main__':
    s=compare(run)
    def rate(k):
        d=s[k].mean(1)/np.array([4536,16728,2997])[:,None]
        return min(d[:,4])*2+min(d.sum(1))+d[:,4].mean()+d.sum(1).mean()*.3
    show(s,sorted(s,key=rate,reverse=True)[:11])
