"""Evaluate the development choice, predefined cost and component controls."""
from replay_control import *
from policy import V_LIKELIHOOD,X_LIKELIHOOD,belief,update,x_value
import policy

def spec():
    return dict(primary=['multi',.95,.95],secondary=['multi',.90,.95],seed=20261228,
        rule='Select a high worst-radius margin with both branches reduced and explicit second-stage pruning. Im2GPS3K only.',
        scope='Earlier studies saw all benchmarks. Conditional on the fixed re-anchoring/redirect rule. Exploratory.',
        hashes={str(p.relative_to(HERE.parent)):sha(p) for p in (HERE/'policy.py',HERE/'evaluate.py',HERE/'replay_control.py',HERE/'dev.csv',
                PARENT/'staged.py',PARENT/'lazy.py',ROOT/'locked.json')})

def bootstrap(delta,group):
    # Identical seven-dimensional rows (group size, five net hits) are exchangeable.
    keys,idx,num=np.unique(group,return_inverse=True,return_counts=True)
    total=np.zeros((len(num),5),dtype=int)
    np.add.at(total,idx,delta)
    unique,n=np.unique(np.column_stack((num,total)),axis=0,return_counts=True)
    b=np.random.default_rng(20261228).multinomial(len(num),n/len(num),size=10000)@unique
    draws=100*b[:,1:]/b[:,:1]
    obs=delta.sum(0)
    leave=obs-total
    return dict(n=len(group),authors=len(num),net=obs.tolist(),macro=pp(delta),
        mean95=np.percentile(draws.mean(1),[2.5,97.5]).tolist(),
        point95=np.percentile(draws,[2.5,97.5],axis=0).tolist(),
        simultaneous_abs95=float(np.percentile(abs(draws-100*delta.mean(0)).max(1),95)),
        positive5_fraction=float((draws>0).all(1).mean()),leave_one_failing=int((leave.min(1)<=0).sum()),
        worst_leave_one=leave.min(0).tolist())

def methods(b):
    e=evidence(b)
    for geom in ('linear','coarse','multi'):
        for mode in ('full','no_sl','no_dst','myopic','open_loop','dempster','support','direct','entropy','spread'):
            if geom!='multi' and mode!='full':continue
            pl=plan(e,mode,geom)
            for v in (.80,.85,.90,.95,1.):
                for x in (.90,.95,.98,1.):
                    name=f'{geom}_{mode}_{v}_{x}'
                    yield name,route(b,pl,v,x,mode)

def diagnostic(b,which):
    # All comparisons are paired, conditional on the observed batch and cutoffs.
    result={}
    n=len(b['ids'])
    for k,r in which.items():
        mv,mx,eligible=r[:3]
        delta=hits(b,*r)-b['ref']
        result[k]=dict(comparisons={mask[5:]:bootstrap(delta[m],b['group'][m]) for mask,m in b.items() if mask.startswith('mask_')},
            saved_steps=int(b['step'][~mv].sum()),reported_steps=int(b['step'].sum()),unknown_step_rows=int(b['missing'].sum()))
        # Randomize X only among eligible rows, holding V fixed and the exact X quota.
        lo=hits(b,mv,np.zeros(n,bool))
        hi=hits(b,mv,eligible)
        random=lo+(hi-lo)*mx.sum()/max(1,eligible.sum())
        result[k]['vs_uniform_X']=pp(hits(b,*r)-random)
    return result

def verify_information(b,r):
    mv,mx,eligible,after,xscore=r
    e=evidence(b)
    # Removing unavailable V observations or candidates must have no effect.
    t=b.copy()
    t['obs']=b['obs'].copy()
    t['obs'][~mv]=99
    t['eligible']=b['eligible'].copy()
    t['eligible'][np.arange(len(mv)),(~mv).astype(int)]^=True
    for key in ('ref','hit','idx','group','ids','step','missing'):t.pop(key)
    changed=route(t,plan(e,geometry='multi'),.95,.95)
    assert all(np.array_equal(a,c) for a,c in zip(changed,r))
    assert np.all(~mx|eligible)
    assert mv.sum()==round(.95*len(mv)) and mx.sum()==round(.95*eligible.sum())

def report(ds):
    b=load(ds)
    check(ds,b)
    rows=[]
    selected={}
    target='multi_full_0.95_0.95'
    extra='multi_full_0.9_0.95'
    old='multi_spread_0.9_1.0'
    for k,r in methods(b):
        rows.append(row(ds,b,k,r))
        if k in (target,extra,old) or k.endswith('_0.95_0.95'):selected[k]=r
    rt=selected[target]
    verify_information(b,rt)
    h=hits(b,*rt)
    audit=diagnostic(b,{k:selected[k] for k in (target,extra,old)})
    comparisons={}
    for k,r in selected.items():
        comp=hits(b,*r)
        comparisons[k]=dict(macro=pp(h-comp),net=(h-comp).sum(0).tolist(),
           changed_V=int(np.sum(rt[0]!=r[0])),changed_X=int(np.sum(rt[1]!=r[1])),
           extra_X=int(rt[1].sum()-r[1].sum()),primary_vs_other=paired(h-comp,b['group']))
    previous=hits(b,*selected[old])
    p=plan(evidence(b),geometry='multi')
    with gzip.open(HERE/(ds+'_primary.csv.gz'),'wt') as f:
        writer=csv.writer(f)
        writer.writerow(['hashed_id','hashed_group','belief','conflict','ignorance','V_priority','V','updated_belief','eligible_X','X_priority','X','V3','primary','previous'])
        for i in range(len(h)):
            writer.writerow([b['ids'][i],b['group'][i],p[1][i],p[3][i],p[4][i],p[0][i],int(rt[0][i]),rt[3][i],
                 int(rt[2][i]),rt[4][i],int(rt[1][i]),*[''.join(map(str,v)) for v in (b['ref'][i],h[i],previous[i])]])
    return rows,dict(audit=audit,comparisons=comparisons)

if __name__=='__main__':
    dest=HERE/'comparison_lock.json'
    if sys.argv[1:]==['freeze']:
        with dest.open('x') as out:json.dump(spec(),out,indent=2)
        sys.exit(0)
    assert __debug__ and json.loads(dest.read_text())==spec()
    table=[]
    notes={}
    for ds in [DEV]+TEST:
        rows,notes[ds]=report(ds)
        table.extend(rows)
        for k,r in notes[ds]['audit'].items():
            m=r['comparisons']['all']
            print(ds,k,m['net'],round(m['macro'],4),round(m['positive5_fraction'],3),flush=True)
    write('results.csv',table)
    dump('audit.json',notes)

