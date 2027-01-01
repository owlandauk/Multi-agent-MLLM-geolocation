from uncertainty40 import *
def controls(b,p,q,now,n,simple,lex):
    pilot=first_wave(b)
    confident=(2*(obs(b)[pilot]>=2).sum()-pilot.sum())>1.96*np.sqrt(pilot.sum())
    yield 'current',q,now,n
    for name,val in metrics40(b,lex).items():
        for key,w in [('soft',val),('avoid',1.-val),('above',val>=val.mean()),('below',val<val.mean())]:
            w=1. if confident else w
            x=simple+w*(now-simple)
            yield (name,key),x+(q-now),x,n
if __name__=='__main__':screen40(controls)
