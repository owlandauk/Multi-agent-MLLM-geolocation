"""Reconcile per-image outcomes, costs and aggregate tables using the standard library."""
import gzip, json, csv, hashlib, math
from pathlib import Path
from collections import Counter

root=Path(__file__).resolve().parent
def read(name):
    with open(root/name) as f:return list(csv.DictReader(f))

def verify():
    budgets=[r for r in read('budgets.csv') if r['policy']=='binomial_0.9_0.9']
    assert len(budgets)==3
    numeric=json.loads((root/'robust.json').read_text())
    output=[]
    for row in budgets:
        ds=row['dataset']
        with gzip.open(root/(ds+'_binomial.csv.gz'),'rt') as f:raw=list(csv.DictReader(f))
        n=len(raw)
        assert len({r['id'] for r in raw})==n==int(row['n'])
        cost=Counter()
        for r in raw:
            for k in ('V','X','N','V3_X','eligible_X'):cost[k]+=int(r[k])
            assert int(r['X'])<=int(r['eligible_X'])
            for k in ('binomial','V3','previous'):
                assert len(r[k])==5 and r[k]==''.join(sorted(r[k])) and set(r[k])<=set('01')
        assert cost['V']==round(.90*n)==int(row['V'])
        assert cost['X']==round(.90*cost['eligible_X'])==int(row['X'])
        assert cost['N']==int(row['N_blocks'])
        assert cost['V3_X']==int(row['base_X'])
        for r in read('matched.csv'):
            if r['dataset']==ds:assert int(r['V'])==cost['V'] and int(r['X'])==cost['X']
        entry={'dataset':ds,'images':n,'V3_V':n,'method_V':cost['V'],'V3_X':cost['V3_X'],'method_X':cost['X'],
               'both_N_blocks':cost['N']}
        net=[]
        for i,k in enumerate((1,25,200,750,2500)):
            rhs=[int(r['binomial'][i]) for r in raw]
            lhs=[int(r['V3'][i]) for r in raw]
            difference=sum(rhs)-sum(lhs)
            net.append(difference)
            assert difference==int(row[f'net_{k}'])
            assert abs(sum(rhs)*100/n-float(row[f'accuracy_{k}']))<1e-6
            entry.update({f'V3_pct_{k}':round(100*sum(lhs)/n,6),f'method_pct_{k}':round(100*sum(rhs)/n,6),
                          f'net_{k}':difference,f'fix_{k}':sum(a>b for a,b in zip(rhs,lhs)),
                          f'break_{k}':sum(a<b for a,b in zip(rhs,lhs))})
        assert net==numeric[ds]['subsets']['all']['net']
        assert math.isclose(20*sum(net)/n,float(row['mean_pp']))
        for key in ('mean_pp','ci_low','ci_high','positive_all5_freq','batches_100','leave_one_failing'):
            entry[key]=row[key]
        assert float(row['positive_all5_freq'])==numeric[ds]['cluster_reallocate']['all5']
        output.append(entry)
    with open(root/'summary.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print({k:sum(r[k] for r in output) for k in ['images','V3_V','method_V','V3_X','method_X','both_N_blocks']})
    for f in ('comparison_lock.json','rescue_lock.json','nested_lock.json'):
        spec=json.loads((root/f).read_text())
        for path,h in spec.get('hashes',{}).items():
            assert hashlib.sha256((root.parent/path).read_bytes()).hexdigest()==h
        if 'code' in spec:assert hashlib.sha256((root/(f.split('_')[0]+'.py')).read_bytes()).hexdigest()==spec['code']

if __name__=='__main__':verify()

