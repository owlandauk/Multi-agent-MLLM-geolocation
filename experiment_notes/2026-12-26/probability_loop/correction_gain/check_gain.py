"""Paired allocation tests. All reported alternatives use identical per-branch quotas."""
from allocation import *

def assess_gain(ds):
    b=data(ds)
    geo=graph_data(ds,b)
    def mix(bits,c=BASELINE,discount=.2):
        sl,dst,plan=bits
        a=old_info(b,sl,dst,plan,discount)
        z=simulate(ds,b,replace(c,sl=sl,dst=dst,plan=plan),geo,True)
        return schedule_scores(ds,b,*[aa+zz for aa,zz in zip(a,z)])
    factorials={k:mix(k) for k in product((0,1),repeat=3)}
    full=factorials[1,1,1]
    core={k:hits(b,*v[-1]).astype(int) for k,v in factorials.items()}
    coefs=contrasts(ds,b,core)
    routes={'combined':full,'previous':schedule_scores(ds,b,*old_info(b)),
        'gain_only':simulate(ds,b,BASELINE,geo,True),
        'graph':mix((1,1,1),replace(BASELINE,graph=True)),
        'no_break':mix((1,1,1),replace(BASELINE,harm=0.)),
        'no_conflict':mix((1,1,1),discount=0.),
        'no_SL':factorials[0,1,1],'no_DST':factorials[1,0,1],'no_plan':factorials[1,1,0]}
    stats={}
    ref=core[1,1,1]
    for k,item in routes.items():
        v,x,el=item[-1]
        assert (v.sum(),x.sum())==QUOTAS[ds] and not (x&~el).any()
        h=hits(b,v,x)
        delta=paired(ref-h,b['group'])
        stats[k]=dict(**summary(ds,b,item[-1]),combined_minus=delta['macro'],ci=delta['macro95'],
                      swaps_v=int((v!=full[-1][0]).sum()//2),swaps_x=int((x!=full[-1][1]).sum()//2))
    names=['combined','previous','gain_only']
    if ds=='yfcc4k':names+=['no_SL','no_DST','no_plan','graph','no_break']
    boot=reallocate(ds,b,custom={k:routes[k] for k in names})
    print(ds,{k:boot[k]['all5'] for k in names},boot['common_cap_draws'],flush=True)
    stats['subsets']={k[5:]:(ref-b['ref'])[mask].sum(0).tolist() for k,mask in b.items() if k.startswith('mask_')}
    return dict(results=stats,contrasts=coefs,bootstrap=boot)

if __name__=='__main__':
    out={}
    for ds in ['yfcc4k',DEV,'yfcc26k']:
        out[ds]=assess_gain(ds)
        save('check.json',out)
