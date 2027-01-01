"""Evaluate the previously missing Qwen3 draws separately, and jointly with the old split."""
import gzip,json,sys
import numpy as np
from restore_cross import Reader,build,COMB,DIR
from q3_part import T,gate,sha,Path,read
import cross_base
from rel_boot import checkpoint,summarize,matched,revised,pick,MODES
import rel_random

ds='yfcc26k'
extra=DIR/'remaining'
full=DIR/'complete'

def setup():
    reader=Reader()
    b=read(ds)
    base=reader.data[ds]
    source=json.load(gzip.open(DIR/'q3_full.gz'))
    plan=source['plan']
    assert plan['base_sha256']==base['hashes']['bare']
    assert plan['script']==sha(Path(__file__).resolve().parents[3]/'yfcc26k_v4'/'infer.py')
    assert plan['model']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    q=source['rows']
    assert len(q)==plan['rows']==21423 and set(q)=={r['id'] for r in base['rows']}
    old=json.load(gzip.open(DIR/'q3_y26.gz'))['rows']
    assert all(q[k]==v for k,v in old.items())
    before=np.load(DIR/(ds+'_q3.npz'))
    mask=~before['mask']
    assert mask.sum()==4695 and np.array_equal(b.tie,before['tie'])
    direct,med=before['direct'].copy(),before['med'].copy()
    def hits(pt,gt):
        return (gate.haversine(*pt,*gt) if pt else np.inf)<=T
    for j in np.flatnonzero(mask):
        r=base['rows'][j]
        assert r['id'] not in old
        coords=[gate.point(dict(lat=p[0],lon=p[1]),'lat','lon') for p in q[r['id']]]
        direct[j]=hits(coords[0],r['gt'])
        draws=[p for p in coords[1:] if p]
        med[j]=hits(gate.medoid(draws) if draws else None,r['gt'])
    for folder,m in [(extra,mask),(full,np.ones(len(mask),bool))]:
        folder.mkdir(exist_ok=True)
        np.savez(folder/(ds+'_q3.npz'),direct=direct,med=med,mask=m,tie=b.tie)
        if not (folder/'q3_y26.gz').exists():(folder/'q3_y26.gz').symlink_to(DIR/'q3_full.gz')
    print('new images, shared photographer images',mask.sum(),np.isin(b.group[mask],b.group[~mask]).sum(),flush=True)
    build(ds,reader,folder=extra)

def combine():
    b=read(ds)
    order=np.argsort(np.argsort(b.tie))
    for c in COMB:
        name=ds+'_cross'+c+'.npz'
        a,z=[dict(np.load(folder/name)) for folder in (DIR,extra)]
        assert set(a)==set(z)
        ix=np.argsort(np.concatenate([a['tie'],z['tie']]))[order]
        out={}
        for k in a:
            if k in ('vquota','xquota','name_count'):continue
            axis=1 if k in ('idx','h') else 0
            out[k]=np.take(np.concatenate([a[k],z[k]],axis),ix,axis)
        out.update(vquota=int(b.v.sum()),xquota=int(b.x.sum()),name_count=int(a['name_count']+z['name_count']))
        assert np.array_equal(out['tie'],b.tie) and np.array_equal(out['ref'],b.ref)
        assert np.array_equal(out['med'],np.load(full/(ds+'_q3.npz'))['med'])
        np.savez(full/name,**out)

def evaluate(folder):
    cross_base.DIR=folder
    runs=[]
    for c in COMB:
        b=cross_base.load(ds,c)
        if runs: assert np.array_equal(b.group,group) and np.array_equal(b.tie,tie)
        group,tie=b.group,b.tie
        d,v=checkpoint(b,ds+'_'+folder.name,c)
        runs.append(d)
    row=summarize(np.mean(runs,axis=0),v)
    row.update(n=len(b.i),X=b.limit,V=int(b.vquota),allpositive=int((np.array(runs)[:,0,0].min(1)>0).sum()))
    (folder/'paired.json').write_text(json.dumps(row))
    print(folder.name,row['n'],row['X'],row['q5'],row['win5'],row['neutral']['pp'],flush=True)

if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='setup':setup()
        elif action=='combine':combine()
        elif action=='stress':
            cross_base.DIR=full
            (full/'stress.json').write_text(json.dumps(rel_random.stress(ds)))
        elif action in ('extra','full'):evaluate(extra if action=='extra' else full)
        else:raise ValueError(action)
