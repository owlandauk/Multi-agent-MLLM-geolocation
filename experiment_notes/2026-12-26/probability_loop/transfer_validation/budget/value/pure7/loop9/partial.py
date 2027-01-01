from specific import *
from dataclasses import replace
def opp(b,sl,dst,look=False):
    D,i,a=b.D[:,:7,:7],b.i,b.a
    e=First(D[i,a,:6],D[i,a,6],b.spec[:,6],a,b.tie)
    nm={'paid':np.zeros(len(i),bool),'nn':np.zeros(len(i),int),
        'near':np.zeros(len(i),bool),'consensus':np.zeros(len(i),bool)}
    opt=replace(REGIONAL,lookahead=look,sl=sl,dst=dst)
    q,_=SequentialPlanner(opt).initial(e,nm)
    return first_stage(D,a,q)
def partial(b,sl=1,dst=1,look=True):
    q=opp(b,sl,dst,look)
    i,a=b.i,b.a
    d=b.D[i,a,6]
    penalty=(d>=1250)&(d<1.e5)
    no=q-.05*penalty
    yes=np.where(b.paid,b.q[sl*2+dst],no) if look else q-.05*penalty*(~((b.D[:,6,9:]<=200)&b.spec[:,9:]).any(1))
    return no,yes
def decision(b,sl=True,dst=True):
    return np.stack([targeted(visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool)),sl,dst)[0]
                   for v,n in product([False,True],repeat=2)])
def fast(name):
    b=cohort7(name); i=b.i
    t=decision(b); core=t[2*b.v+b.paid,i]
    p,u,_=forecast(name);post=updated(b,p)
    d=b.D[i,b.a,6]
    out={}
    for look in [False,True]:
        q0,q1=partial(b,look=look)
        q,t0,n=policy7(b,post,u)
        for frac in [0,.5,.75,1.]:
            first=take(d,b.paid,b.tie,round(b.nlim*frac))
            base=np.where(first,q1,q0)
            for tag,w in [('bell',q),('my',t0),('simple',immediate(b,1,1))]:
                adj=w-immediate(b,1,1)
                priority=base+(~first)*adj
                # no pilot responses needed for unadapted base
                if frac<1:priority+=5*first_wave(b)
                v=take(priority,i>=0,b.tie,b.vlim)
                assert frac==1 or v[first_wave(b)].all()
                new=first|take(n[i,v.astype(int)],~first,b.tie,b.nlim-first.sum())
                k=t[2*v+new,i]
                out[str(int(look))+'/'+str(frac)+tag]=score(b,k,core)
    return out
if __name__=='__main__':
    data=[fast(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
