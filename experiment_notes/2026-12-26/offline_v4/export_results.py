"""One row per dataset, suite, method. Check source totals and per-photo audit files."""
import csv, gzip, json
from pathlib import Path


def load(file):
    return json.loads(Path(file+'.json').read_text())


def export():
    levels=[1,25,200,750,2500]
    fields=['acc','pp','net','fixes','breaks','p']
    table=[]
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        main=load(ds)
        n=main['n']
        src={'grid':main,'same':load(ds+'_same'),'explore':load(ds+'_explore')}
        if ds!='yfcc26k':
            src.update(expanded=load(ds+'_expanded'),t0=load('supplement')[ds],budget=load('budget')[ds],
                       lean=load('lean')[ds])
        if ds=='yfcc4k':
            src['ablate']=load('ablate')
            src['x_seeds']={'results':{k:v for k,v in load('robust').items() if k.isdigit() or k=='no_name'}}
            src['q_seeds']={'results':load('budget_checks')['seeds']}
        for suite,data in src.items():
            selected=data.get('selected',data.get('primary',{}))
            for method,r in data['results'].items():
                assert r['net']==[a-b for a,b in zip(r['fixes'],r['breaks'])]
                assert abs(20*sum(r['net'])/n-r['macro'])<1e-8
                for a,d,b in zip(r['acc'],r['net'],main['results']['V3']['acc']):
                    assert abs(a-b-d*100/n)<1.1e-6
                extra=suite in ('t0','budget','q_seeds','explore','x_seeds','ablate','lean')
                locked=method in selected.values() or (suite in ('same','expanded') and method=='Primary')
                status='follow_up' if extra else ('dev_selected' if locked else 'control_or_grid')
                if method=='V3':status='baseline'
                calls=r.get('calls',r.get('budget',{}).get('k',''))
                branch=''
                if calls!='':
                    if suite in ('budget','q_seeds','lean'):branch='extra_Q'
                    elif suite=='grid':branch=method.split('EG_')[1].split('_')[0]
                    elif suite=='x_seeds':branch='X'
                    else:branch=method.split('_')[0]
                table.append([ds,n,suite,method,status,int(locked),int(min(r['net'])>0),
                              *[v for k in fields for v in r[k]],r['macro'],branch,calls,r.get('samples',''),
                              r.get('n_geo',''),r.get('random_pp',r.get('vs_random_macro_pp','')),r.get('random_p','')])
    with open('all_results.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','n','suite','method','stage','chosen_in_suite_on_dev','strict_5_of_5',
                    *[f'{k}_{t}km' for k in fields for t in levels],'macro_pp','routed_branch','assigned_images',
                    'mean_draws','n_geo_images','vs_equal_budget_random_pp','random_p_one_sided'])
        w.writerows(table)
    print(len(table),'dataset/policy rows')


def check_hits(file,cols):
    rows={}
    with gzip.open(file+'.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            ds=r.get('dataset','yfcc4k')
            current=rows.setdefault(ds,{})
            assert r['row_hash'] not in current
            current[r['row_hash']]=r
    for ds,v in rows.items():
        assert len(v)==load(ds)['n']
        for k,ref in cols(ds).items():
            for i in range(5):
                pairs=[(int(row['v3'][i]),int(row[k][i])) for row in v.values()]
                assert pairs.count((0,1))==ref['fixes'][i]
                assert pairs.count((1,0))==ref['breaks'][i]
                assert abs(sum(b for a,b in pairs)/len(v)*100-ref['acc'][i])<1e-6
    print(file,'OK')


if __name__=='__main__':
    check_hits('same_input_hits',lambda ds:{'candidate':load('supplement')[ds]['candidate']})
    check_hits('paired_hits',lambda ds:{k:load(ds+'_expanded')['results'][j] for k,j in
                                      [('full','Primary'),('off','X_off'),('routed','X_stop_0.001')]})
    check_hits('budget_hits',lambda ds:{k:load('budget')[ds]['results']['T0_to_6_'+j] for k,j in
                                      [('all_six','all'),('t0_only','off'),('routed','stop')]})
    for tag in ('im2gps3k','yfcc4k'):
        check_hits(tag+'_lean_hits',lambda ds:{'lean':load('lean')[ds]['results']['no_N_no_X'],
                                             'city':load('budget')[ds]['results']['T0_to_6_stop'],
                                             'all_six':load('lean')[ds]['results']['all_six']})
    export()
