"""Report prespecified failure criteria across alternative deployment budgets."""
from robust import *

def audit_budget(ds):
    b=load(ds)
    info=info_for(b)
    rows=[]
    for v,x in [(.85,.85),(.90,.90),(.95,.90),(.95,.80)]:
        rt=schedule(b,info,v,x)
        r=row(ds,b,'binomial_'+str(v)+'_'+str(x),rt)
        h=hits(b,*rt)
        delta=h-b['ref']
        checks=bootstrap(delta,b['group'])
        batch=order_check(b,info,v,x)
        cl=resampled(b,info,v,x)
        assert np.array_equal(rt[1],pick(b,v,x,mode='no_sl')[1])
        values=dict(v_quota=v,x_quota=x,**r,base_X=int(b['refx'].sum()),reported_steps=int(b['step'].sum()),
                    ci_low=cl['mean95'][0],ci_high=cl['mean95'][1],positive_all5_freq=cl['all5'],
                    batches_100=batch['all5'],leave_one_failing=checks['leave_one_failing'],
                    subset_min=int(min(delta[m].sum(0).min() for k,m in b.items() if k.startswith('mask_'))))
        for t,q in zip(T,cl['frequency']):values['boot_positive_'+str(t)]=q
        rows.append(values)
        print(ds,v,x,r['saved_X'],r['min_net'],values['subset_min'],round(r['mean_pp'],3),cl['all5'],batch['all5'],flush=True)
    return rows

if __name__=='__main__':
    rows=[]
    for ds in [DEV]+TEST:rows.extend(audit_budget(ds))
    write('budgets.csv',rows)

