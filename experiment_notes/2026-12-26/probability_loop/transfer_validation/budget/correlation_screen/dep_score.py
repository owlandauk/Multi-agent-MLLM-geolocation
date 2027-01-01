from dep_data import *
from dep_terminal import visible,alternatives
from sys import argv

def terminal(b):
    h=b.hit;i=b.i
    x=old(b)['gain_inactive']
    k=np.where(x,b.k,b.s)
    masks=alternatives(visible(b.D,b.v,x),b.a,k,b.city,b.v&b.specific)
    return {name:(h[i,t]-h[i,k]).sum(0) for name,t in masks.items()}

def compare(f,comb=('123','145','245','345')):
    data=[[f(base(get(ds,c))) for c in comb] for ds in [DS[1],DS[2],DS[0]]]
    return {k:np.array([[v[k] for v in group] for group in data]) for k in data[0][0]}

def show(scores,keys):
    for k in keys:
        d=scores[k].mean(1)
        print(k,'total',d.sum(1).round(1),'broad',d[:,4].round(1),'Y4k',d[0].round(1))
if __name__=='__main__':
    s=compare(terminal)
    def rate(k):
        d=s[k].mean(1)/np.array([4536,16728,2997])[:,None]
        return min(d[:,4])*5+min(d.sum(1))+d[:,4].mean()+d.sum(1).mean()*.3
    for func in [rate,lambda k:s[k][0,:,4].mean(),lambda k:s[k][1].sum()]:
        show(s,sorted(s,key=func,reverse=True)[:5])
