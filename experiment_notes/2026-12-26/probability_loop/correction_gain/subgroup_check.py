"""Remove shared photographers or known placeholder rows, then reallocate both quotas."""
from check_regional import *

def check(ds,field):
    b=data(ds)
    t,_,ps,banks=regional_plans(ds,b)
    keep=b[field]
    nv,nx=QUOTAS[ds]
    label='subset_'+ds
    QUOTAS[label]=(round(nv*keep.mean()),round(nx*keep.mean()))
    def sub(bank):
        return {k:bank[k][keep] for k in ('hit','ref','group','ids','tie','eligible')}
    small,old=sub(t),sub(b)
    cases={}
    for k in ('main','old','terminal_only'):
        cases[k]=schedule_scores(label,small,*[q[keep] for q in ps[k][:3]])
    boot=resample(label,small,cases,reps=2000,seed=9210017,banks=dict(old=old))
    net={k:(hits(old if k=='old' else small,*r[-1])-small['ref']).sum(0).tolist() for k,r in cases.items()}
    print(ds,field,int(keep.sum()),net,{k:boot[k]['all5'] for k in cases},flush=True)
    return dict(n=int(keep.sum()),groups=len(np.unique(small['group'])),quotas=QUOTAS[label],net=net,bootstrap=boot)
if __name__=='__main__':
    save('subgroups.json',dict(no_placeholder=check('yfcc4k','mask_no_placeholder'),
        authors=check('yfcc26k','mask_no_dev_or_4k_author')))
