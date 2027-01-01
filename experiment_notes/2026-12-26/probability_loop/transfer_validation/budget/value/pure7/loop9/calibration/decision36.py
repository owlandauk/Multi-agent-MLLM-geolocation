"""Measure the pilot tendency for the V decision to discard direct support."""
from locked35 import *
from conservative35 import generate
from chance35 import screen35
from scenarios14 import groups
def agreement36(b,t,cache):
    pilot,near,weight=cache
    i=b.i[pilot]
    x,y=[np.where(j>=14,j-14,j) for j in (t[0,i],t[2,i])]
    gap=b.D[i,x,y]
    def support(j,r):
        return (b.D[i,j,:6]<=r).mean(1)
    def reliability(r):
        old,new=support(x,r),support(y,r)
        precise=(b.D[i,y,7]<r)&b.spec[i,7]&b.text[i,7]
        fix=(new>old)&precise
        backfire=(new<old)&~precise
        return np.stack([new-old,fix*1.-backfire,precise*(1-new),(new-old)*precise,
                         (new-old)*(gap>r),precise*new,(gap>r)*(new>=old)],1)
    events=np.concatenate([reliability(r) for r in (200,750,2500)],1)
    signals=np.zeros((len(pilot),events.shape[1]))
    signals[i]=events-events.mean(0)
    return (weight[:,None]@signals[near])[:,0]/(8+weight.sum(1,keepdims=True))
def features36():
    parent=geoinfo('original').named[:,:6]
    groups0=groups()
    from potential32 import compact32
    for j,(b,x,t,p,q,now,n,simple,h) in enumerate(compact32()):
        w=geoinfo(DEV[j]).named[:,:6] if j<3 else parent[next(groups0)]
        a=agreement36(b,t,neighbors32(b,w))
        yield b,np.c_[x,a],t,p,q,now,n,simple,h
def controls36(b,p,q,now,n,t,x):
    approved=selector(b,p)['agree']
    move=x[:,7]-x[:,4]
    delta=.2*move*(1-approved)
    q=q+delta;now=now+delta
    yield 'current',q,now,n
    for j in range(7):
        a=x[:,12+j::7]
        for tag,w in [('local',a[:,0]),('far',a[:,2]),('multi',a.mean(1))]:
            for label,sign in [('loss',np.minimum(w,0)),('joint',w)]:
                adj=.2*sign
                yield (j,tag,label),q+adj,now+adj,n
if __name__=='__main__':
    import chance35
    chance35.compact32=features36
    y=screen35(controls36)
