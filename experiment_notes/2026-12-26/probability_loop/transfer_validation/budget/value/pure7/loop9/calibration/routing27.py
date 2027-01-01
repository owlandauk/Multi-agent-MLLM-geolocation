from clutter27 import *
from conservative26 import investigate

def prior27(b,sl=True,dst=True):
    empty=np.zeros(len(b.i),bool)
    s=visible(b,empty,empty)
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    bg=background27(b,s,750)[:,:,1]
    raw,fused=fit27(s,np.exp(-.5*(D/750)**2),bg,.5,sl,dst)
    j=np.where(valid,fused,-1e9).argmax(1)
    prob=softmax(np.where(valid,fused*20,-1e9),axis=1)
    supported=(prob[:,None]*(D<=750)).sum(2)
    g=supported[:,6];h=supported[i,a]
    return dict(g=g,a=h,margin=np.abs(g-h), conflict=1.-supported.max(1),
                residual=1.-np.maximum(g,h), broad=(D[i,j,6]>2500)*1.,
                strong=supported[i,j],generic=bg[:,6],rare=bg[i,a],
                overlap=(g+h).clip(0,1),contrast=bg[:,6]-bg[i,a])
def routes27(b,p,u,q,now,n,simple):
    features=prior27(b)
    for name,w in features.items():
        w=w-np.mean(w)
        if name in ('generic','rare','contrast'):w=w*10
        for sign in (-1.,1.):
            for gain in [.025,.1]:
                change=sign*gain*w
                yield (name,sign,gain),q+change,now+change
if __name__=='__main__':investigate(routes27)
