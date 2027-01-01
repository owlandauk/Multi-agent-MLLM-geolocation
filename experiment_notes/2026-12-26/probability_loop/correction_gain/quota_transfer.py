"""Paired sensitivity to a 2% change of each quota, and 2x2x2 component checks."""
from confirm import *

def study(ds):
    b=data(ds)
    nm=names(ds,b)
    cases=scores(ds,b,nm)
    core={}
    for sl,dst,plan in product((0,1),repeat=3):
        # Keep the simple stop decision in both arms. Vary only planning and feedback.
        r=info(ds,b,nm,replace(MAIN,sl=sl,dst=dst,lookahead=plan,feedback=plan))[-1]
        core[sl,dst,plan]=hits(b,*r).astype(int)
    effects=contrasts(ds,b,core)
    for name,bits in [('main',(1,1,1)),('no_SL',(0,1,1)),('reactive',(1,1,0)),('no_DST',(1,0,1))]:
        assert np.array_equal(core[bits],hits(b,*cases[name][-1]))
    rows=[]
    for dv,dx in product((.98,1.,1.02),repeat=2):
        vquota,xquota=QUOTAS[ds]
        nv,nx=round(vquota*dv),round(xquota*dx)
        ids=np.arange(len(b['ids']))
        batch={}
        for k,(q,x0,x1,_) in cases.items():
            v=take(q,np.ones(len(q),bool),b['tie'],nv)
            el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
            x=take(np.where(v,x1,x0),el,b['tie'],nx)
            batch[k]=hits(b,v,x)
        for k,h in batch.items():
            diff=h-b['ref']
            a=batch['main']-h
            n=diff.sum(0)
            rows.append(dict(ds=ds,V=nv,X=nx,policy=k,net_min=n.min(),pp=round(pp(diff),6),
                             main_advantage=round(pp(a),6),**{str(t):z for t,z in zip(T,n)}))
    print(ds,'win5',[(k,sum(int(r['net_min']>0) for r in rows if r['policy']==k)) for k in ('previous','main','posterior')],flush=True)
    return rows,effects
if __name__=='__main__':
    rows,eff=[],[]
    for ds in [DEV]+TEST:
        r,e=study(ds)
        rows+=r
        eff+=e
    dump_csv('quota_transfer.csv',rows)
    dump_csv('independent.csv',eff)
