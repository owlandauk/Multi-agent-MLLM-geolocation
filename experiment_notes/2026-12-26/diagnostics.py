"""Follow-up diagnostics. Run after routing.py dev and apply. These are exploratory."""
import json
from pathlib import Path
import numpy as np
from routing import REPORTS, load_split, gate, masks, hit, compare, pct, paired, distance, sha, SEED

OUT=Path(__file__).resolve().parent
policy=json.loads((OUT/'policy.json').read_text())['policy']


def boot(x):
    # Re-draw images with their observed decisions fixed. Preserve the 5 linked outcomes.
    v,c=np.unique(x,axis=0,return_counts=True)
    draws=np.random.default_rng(SEED).multinomial(len(x),c/len(x),size=10000)
    acc=100*draws@v/len(x)
    return np.percentile(np.column_stack([acc,acc.mean(1)]),[2.5,97.5],axis=0).round(4).tolist()


def lazy(rows,cfg):
    # Explicitly mask X and precomputed distances to it when the choice is independent of X.
    decision=[]
    requested=[]
    for row in rows:
        hidden=dict(row,X=None,dXG=float('inf'),
                    dist={k:dict(v,dXA=float('inf')) for k,v in row['dist'].items()})
        p,act=gate.decide(hidden,cfg)
        far=bool(hidden['G'] and hidden['g_city'] and hidden['dist']['medoid6']['dGA']>cfg['tau_x'])
        need=bool(hidden['anchors']['medoid6'] and act!='consensus_override' and (act!='refine_v6b' or far))
        requested.append(need)
        decision.append(gate.decide(row,cfg) if need else (p,act))
    expected=[gate.decide(row,cfg) for row in rows]
    assert decision==expected
    return dict(n=len(rows),queried=sum(requested),saved_pct=round(100*(1-np.mean(requested)),4),
                differing_actions_or_coordinates=sum(a!=b for a,b in zip(decision,expected)))


def extra(rows):
    anchor=[r['q5'] for r in rows]
    h5=hit(anchor,rows)
    h3=hit([r['q3'] for r in rows],rows)
    named=np.array([r['named'] for r in rows])
    select=dict(masks(rows))
    uncertain=dict(masks(rows,3))['dispersed_50']
    adaptive=np.where(uncertain[:,None],h5,h3)
    output={'sample3_to_5':dict(mean_draws=3+2*uncertain.mean(),vs5=paired(adaptive,h5),
                                  ci_vs5=boot(adaptive-h5))}
    for key in ['V','X']:
        r0=policy[key]['radius']
        eligible=np.array([distance(r['q5'],r[key])<=r0 for r in rows])
        expert=hit([r[key] for r in rows],rows)
        all_h=np.where(eligible[:,None],expert,h5)
        route=select[policy[key]['primary']]
        chosen=np.where(route[:,None],all_h,h5)
        output[key]=dict(accepted=int((route&eligible).sum()),ci_vs5=boot(chosen-h5),ci_vs_full=boot(chosen-all_h),
                         named_net=(all_h-h5)[named].sum(axis=0).tolist(),
                         blank_net=(all_h-h5)[~named].sum(axis=0).tolist())
    # No extra radius sweep. Reuse 1000 km and use only pre-expert quantities for assignment.
    # Run the same "named only" rule at 3, 5 and adaptive 3-5 direct samples.
    for name,p in [('3',[r['q3'] for r in rows]),('5',anchor),
                   ('adaptive',[r['q5'] if flag else r['q3'] for r,flag in zip(rows,uncertain)])]:
        base=hit(p,rows)
        h=hit([r['V'] if distance(a,r['V'])<=policy['V']['radius'] else a for a,r in zip(p,rows)],rows)
        route=np.where(named[:,None],h,base)
        output['named_'+name]=dict(vs_base=compare(base,h,named),vs5=paired(route,h5),ci_vs5=boot(route-h5))
    return output


report={'policy_sha256':sha(OUT/'policy.json')}
for ds in REPORTS:
    rows,cfg,_=load_split(ds)
    report[ds]={'lazy':lazy(rows,cfg)}
    if ds!='yfcc26k':
        report[ds].update(extra(rows))
    print(ds,report[ds]['lazy'],flush=True)
    del rows
(OUT/'diagnostics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
