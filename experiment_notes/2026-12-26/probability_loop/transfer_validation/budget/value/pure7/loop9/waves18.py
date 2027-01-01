"""Sequentially update response probabilities while spending the fixed V budget."""
from locked17 import *
from duplicate17 import development
from scenarios14 import groups
from groups12 import slice12

def waves(b,raw,u,sl=True,dst=True,policy='full',fractions=(.75,),update='all'):
    first=first_wave(b)
    paid=first.copy()
    prior=posterior(b,raw,paid)
    vscore=None
    for fraction in (*fractions,None):
        q,now,n=route12(b,prior,u,sl,dst)
        vscore=(q if policy=='full' else now)+5.*paid
        if fraction is None:break
        new=take(vscore,b.i>=0,b.tie,int(len(b.i)*fraction))
        assert np.all(new[paid])
        if update=='all':prior=posterior(b,raw,new)
        elif update=='fresh':prior=posterior(b,prior,new&~paid)
        elif update=='mix':prior=.5*prior+.5*posterior(b,raw,new)
        elif update=='local':prior=posterior(b,raw,new&~first)
        paid=new
    assert np.all(take(vscore,b.i>=0,b.tie,b.vlim)[paid])
    return vscore,n,paid,prior

def cases18():
    for name in DEV:
        b=cohort7(name)
        p,u,_=forecast(name)
        if name!='original':
            with np.load(F17/name/'arms.npz') as z:t=z['t111']
        else:
            t=revise_table(b,restore(b,table(name)))
            t=enhanced(b,revised(b,t,geoinfo(name).named),lookup15(name,b))
        yield name,scoring(name),p,u,t
        if name=='original':
            # Group stress on the same geographic endpoint table. An exact
            # recalculation of batch-dependent terms follows for any finalist.
            cache=scoring(name)
            for j,idx in enumerate(groups()):
                yield str(j),slice12(cache,idx),p[idx],u[idx],t[:,idx]
def scan18():
    allrows=[]
    for name,b,p,u,t in cases18():
        q,now,n=route12(b,updated(b,p),u)
        full=b.hit[b.i,simulate(b,t,q,n)].sum(0)
        rows={}
        for fractions in [(),(.625,),(.75,),(.8,),(.625,.75)]:
            for update in (['all','mix','fresh','local'] if fractions else ['all']):
                ans=[]
                for mode in ('full','myopic'):
                    h,r,mask,post=waves(b,p,u,policy=mode,fractions=fractions,update=update)
                    hit=b.hit[b.i,simulate(b,t,h,r)].sum(0)
                    ans.append(hit)
                rows[str(fractions)+update]=np.r_[ans[0]-full,(ans[0]-ans[1]).sum()]
        allrows.append(rows)
    for k in allrows[0]:
        y=np.stack([r[k] for r in allrows])
        print(k,y[:3,:5].sum(1),y[:3,5],(y[3:,5]>0).sum(),y[3:,5].sum(),y[3:,:5].sum())
if __name__=='__main__':scan18()
