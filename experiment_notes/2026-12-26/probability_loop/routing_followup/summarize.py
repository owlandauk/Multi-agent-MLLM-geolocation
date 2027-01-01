"""Audit the chosen method from the exported hit strings without model outputs or labels."""
from pathlib import Path
import csv,gzip,json,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
def read(ds,kind):
    with gzip.open(HERE/(ds+'_'+kind+'.csv.gz'),'rt') as f:
        return list(csv.DictReader(f))

def hits(rows,k):
    return np.array([list(map(int,r[k])) for r in rows],dtype=int)

def build():
    rounds=json.loads((HERE/'staged.json').read_text())
    checks=json.loads((HERE/'validation.json').read_text())
    table=[]
    for ds in ('im2gps3k','yfcc4k','yfcc26k'):
        r=read(ds,'staged')
        b=read(ds,'branches')
        j=read(ds,'joint')
        assert len(set(m['id'] for m in r))==len(r)
        assert [m['id'] for m in r]==[m['id'] for m in b]==[m['id'] for m in j]
        h=hits(r,'supported_90_fixed_hits')
        reference=hits(j,'V3_3')
        change=h-reference
        n=len(r)
        assert n==checks[ds]['n']
        ix=np.lexsort(([x['ties'] for x in b],-np.array([float(x['score']) for x in b])))
        selected=np.zeros(n,bool)
        selected[ix[:round(.9*n)]]=True
        assert np.array_equal(selected,[int(x['supported_90_fixed_V']) for x in r])
        calls=np.array([[int(row['supported_90_fixed_'+k]) for k in ('V','X','N')] for row in r])
        assert calls.sum(0).tolist()==checks[ds]['batch_quota']['calls']
        original=np.array([[1,int(row['V3_X']),int(row['V3_N'])] for row in b])
        assert np.array_equal(calls[:,2],original[:,2])
        assert np.all(calls.sum(0)<=original.sum(0))
        assert np.all(h[:,1:]>=h[:,:-1])
        for key in rounds[ds]['supported_90_fixed']:
            mask=np.array([int(t[key]) for t in j],bool)
            t=rounds[ds]['supported_90_fixed'][key]
            assert t['n']==int(mask.sum()) and t['net']==change[mask].sum(0).tolist()
            assert np.isclose(t['macro'],100*change[mask].mean())
            row=dict(dataset=ds,subset=key,n=t['n'],macro_gain_pp=t['macro'],
                     ci_low=t['macro95'][0],ci_high=t['macro95'][1],positive5=int(t['win5']))
            for name,m in [('ref',original),('policy',calls),('saved',original-calls)]:
                row.update({name+'_'+k:int(x) for k,x in zip(('V','X','N_blocks'),m[mask].sum(0))})
            for name,z in [('V3_pct',reference),('policy_pct',h),('net',change),
                          ('fixes',change==1),('breaks',change==-1)]:
                vals=z[mask].sum(0) if name in ('net','fixes','breaks') else 100*z[mask].mean(0)
                row.update({name+'_'+str(t):x for t,x in zip((1,25,200,750,2500),vals)})
            table.append(row)
    with (HERE/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print('All checks passed.',{k:sum(r[k] for r in table if r['subset']=='all') for k in ('n','ref_V','ref_X','policy_V','policy_X','saved_V','saved_X')})
    files=sorted(p for p in HERE.iterdir() if p.suffix in ('.csv','.gz','.json','.py','.sh'))
    (HERE/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in files))
if __name__=='__main__':build()

