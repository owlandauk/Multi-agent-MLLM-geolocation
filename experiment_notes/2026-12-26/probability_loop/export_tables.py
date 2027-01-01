"""Cross-check per-image scores and export compact comparison tables."""
from evaluate_loop import *

def check(path,tables):
    with gzip.open(ROOT/path,'rt') as f:rows=list(csv.DictReader(f))
    assert len({r.get('id',r.get('hashed_id')) for r in rows})==len(rows)
    for k,t in tables.items():
        if k not in rows[0]:continue
        hits=np.array([list(map(int,r[k])) for r in rows])
        base=np.array([list(map(int,r['V3'])) for r in rows])
        assert t['net']==(hits-base).sum(0).tolist() and t['acc']==(100*hits.mean(0)).round(6).tolist()
    print(path,len(rows),'OK')

def export():
    assert lock()==json.load(open(ROOT/'locked.json'))
    assert sha(ROOT/'guarded.py')==json.load(open(ROOT/'followup.json'))['code']
    with open(ROOT/'all_methods.csv','w',newline='') as af,open(ROOT/'paired.csv','w',newline='') as pf,open(ROOT/'early_stop.csv','w',newline='') as ef:
        aw=csv.writer(af);pw=csv.writer(pf);ew=csv.writer(ef)
        aw.writerow(['dataset','n','suite','method','alias_of','five_strict_vs_v3','macro_delta_pp']+
              [f'{f}_{t}km' for f in ('accuracy_pct','net','delta_pp','fixes','breaks') for t in T])
        pw.writerow(['dataset','subset','n','photographers','comparison','five_strict','macro_pp','low95','high95','max_abs_band95']+
              [f'{f}_{t}km' for f in ('net','delta_pp','low95','high95') for t in T])
        ew.writerow(['dataset','policy','n','unchanged_indices','saved_of_5N','percent_saved','mean_draws','saved_0_3_5']+
                    [f'stop_at_{t}' for t in range(6)])
        for ds in [DEV]+TEST:
            a=json.load(open(ROOT/(ds+'_audit.json')))
            b=json.load(open(ROOT/(ds+'_guard.json')))
            check(ds+'_hits.csv.gz',a['results'])
            check(ds+'_guard_hits.csv.gz',{'guarded_200':b['results']['multi_previous_200'],'previous':b['results']['previous'],'V3':a['results']['V3']})
            for suite,table in [('main',a),('post_hoc',b)]:
                for k,v in table['results'].items():
                    aw.writerow([ds,a['n'],suite,k,a['matches'].get(k,''),int(min(v['net'])>0),v['macro'],
                                 *v['acc'],*v['net'],*v['pp'],*v['fixes'],*v['breaks']])
                for subset,c in table['contrast'].items():
                    for k,v in c.items():
                        pw.writerow([ds,subset,v['n'],v['groups'],k if suite=='main' else k+'__vs__V3',int(v['win5']),
                                     v['macro'],*v['macro95'],v['sim_bound'],*v['net'],*v['pp'],*v['ci'][0],*v['ci'][1]])
            for k,v in a['certs'].items():
                assert sum(v['stops'])==a['n'] and v['changed']==0
                ew.writerow([ds,k,a['n'],a['n']-v['changed'],v['saved'],v['saved_pct'],v['calls'],v['batched_03_5'],*v['stops']])

if __name__=='__main__':export()

