"""Local stability check for YFCC4k. Each budget is shared by every arm."""
from check_gain import *
def local():
    ds='yfcc4k'
    b=data(ds)
    nv,nx=QUOTAS[ds]
    choices={}
    for bits,k in [((1,1,1),'combined'),((0,1,1),'no_SL'),((1,0,1),'no_DST'),((1,1,0),'no_plan')]:
        sl,dst,plan=bits
        a=old_info(b,*bits)
        z=simulate(ds,b,replace(BASELINE,sl=sl,dst=dst,plan=plan),None,True)
        choices[k]=tuple(aa+zz for aa,zz in zip(a,z))
    choices['hybrid']=old_info(b)
    rows=[]
    for dv,dx in product((-.02,0.,.02),repeat=2):
        vquota,xquota=round(nv*(1+dv)),round(nx*(1+dx))
        for k,(q,x0,x1) in choices.items():
            v=take(q,np.ones(len(q),bool),b['tie'],vquota)
            el=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
            x=take(np.where(v,x1,x0),el,b['tie'],xquota)
            h=hits(b,v,x)-b['ref']
            _,i=np.unique(b['group'],return_inverse=True)
            count=np.zeros((i.max()+1,5),int)
            np.add.at(count,i,h)
            rows.append(dict(V=vquota,X=xquota,policy=k,pp=round(pp(h),6),
                             worst_group_removal=(h.sum(0)-count).min(),
                             **{str(t):n for t,n in zip(T,h.sum(0))}))
    dump_csv('quota.csv',rows)
    full=np.array([r['pp'] for r in rows if r['policy']=='combined'])
    print('positive at 5',sum(min(r[str(t)] for t in T)>0 for r in rows if r['policy']=='combined'))
    for k in choices:
        val=np.array([r['pp'] for r in rows if r['policy']==k])
        print(k,int((full>val).sum()),int((full==val).sum()),np.round((full-val).mean(),4))
if __name__=='__main__':local()
