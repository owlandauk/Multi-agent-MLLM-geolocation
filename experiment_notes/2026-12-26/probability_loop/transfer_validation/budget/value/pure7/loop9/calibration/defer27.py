from routing27 import *
def controls27(b,p,u,q,now,n,simple):
    features=prior27(b)
    broad=features['broad']
    for name,w in [('raw',broad),('opportunity',broad*n[:,0]),('vague',broad*p[:,:2].sum(1)),
                   ('reliable',broad*features['strong']),('specific',broad*p[:,2:].sum(1)),
                   ('independent',broad*(1-p[:,2:5].sum(1))),('risk',broad*(1-features['a'])),
                   ('likely',broad*(p[:,0]+p[:,7])),('contrast',broad*features['margin'])]:
        for gain in [.05,.1,.2]:
            yield (name,gain),q-gain*w,now-gain*w
if __name__=='__main__':investigate(controls27)
