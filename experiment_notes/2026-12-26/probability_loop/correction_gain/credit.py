"""Credit assignment across planning, observation, and stopping. All alternatives share the same gate."""
from confirm import *

def measure(ds):
    b=data(ds)
    nm=names(ds,b)
    baseline=info(ds,b,nm,MAIN)
    def eval_route(q,a,z):
        return schedule_scores(ds,b,q,a,z)[-1]
    out={}
    for look,update in product((False,True),repeat=2):
        label=('forecast' if look else 'myopic')+('_update' if update else '_open')
        out[label]=info(ds,b,nm,replace(MAIN,lookahead=look,feedback=update))
    q,off,on,r=baseline
    offq,a0,a1,react=out['myopic_open']
    # Share the stop and conflict features of the reactive comparator in every row.
    # Condition the posterior only when the V response carries a precision tag.
    fine=b['v_street']|b['v_city']
    informative=(b['av']<1e5)&fine
    for use,mask in [('precise',informative),('coarse',~fine),('local',b['av']<=750),('distant',b['av']>750)]:
        for ptag,p in [('forecast',q),('myopic',offq)]:
            out[ptag+'_'+use]=schedule_scores(ds,b,p,off,np.where(mask,on,a1))
    # Forecast value is downweighted to limit the cost of a misspecified likelihood.
    for scale in (.25,.5,.75):
        v=offq+scale*(q-offq)
        out[f'forecast_{scale}']=schedule_scores(ds,b,v,off,on)
    rows=[]
    for name,item in out.items():
        h=hits(b,*item[-1])
        diff=h-hits(b,*react)
        z=summary(ds,b,item[-1])
        a=paired(diff,b['group'])
        rows.append(dict(ds=ds,policy=name,pp=z['pp'],effect=round(pp(diff),5),
                         gain=int((diff>0).sum()),loss=int((diff<0).sum()),lo=a['macro95'][0],hi=a['macro95'][1],
                         **{str(t):x for t,x in zip(T,z['net'])}))
    return rows
if __name__=='__main__':
    rows=[measure(ds) for ds in [DEV]+TEST]
    dump_csv('credit.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],*[r['gain']-r['loss'] for r in group])
