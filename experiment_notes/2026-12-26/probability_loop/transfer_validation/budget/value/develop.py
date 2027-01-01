from dv_replay import *
from controller import alternatives

def screen(b):
    frozen(b)
    scores=dict(b.orders,**alternatives(*b.f,b.orders['plan']))
    return {name:b.delta[select(b,z)].sum(0) for name,z in scores.items()}

if __name__=='__main__':
    s=compare(screen)
    show(s,s.keys(),'plan')
    for k in ('upper','net','cautious','all_mass','stronger','up2'):
        print(k, 'vs neutral', (s[k]-s['neutral']).sum(2).mean(1), 'vs plan counts', ((s[k]-s['plan']).sum(2)>0).sum(1))
