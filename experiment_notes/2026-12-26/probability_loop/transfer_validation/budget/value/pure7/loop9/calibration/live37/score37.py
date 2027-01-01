"""Score sealed predictions, then calculate paired creator-bootstrap differences."""
import json, hashlib, os
import numpy as np
from pathlib import Path
out=Path('stream')
def load(p):return json.loads(Path(p).read_text())
def distance(a,b):
    lat,lon=np.radians(a).T
    phi,lam=np.radians(b).T
    h=np.sin(.5*(phi-lat))**2+np.cos(lat)*np.cos(phi)*np.sin(.5*(lam-lon))**2
    return 12742*np.arcsin(np.sqrt(np.clip(h,0,1)))
def score():
    data=load(out/'predictions.json')
    frozen=load(out/'sealed.json')
    arms=data['arms']
    ids=data['ids']
    assert frozen['full']==arms['full'] and ids==frozen['ids']==load('osv_ready.json')
    assert all(frozen['phases'][s]==data['phases'][s] for s in frozen['phases'])
    spec=load('osv5m_test_3000.json')['rows'][:len(ids)]
    assert [r['image_id'] for r in spec]==ids and len(set(ids))==len(ids)
    groups,index=np.unique([r['group'] for r in spec],return_inverse=True)
    truth=load('osv_truth.json')
    gt=np.array([truth[i] for i in ids])
    assert np.isfinite(gt).all() and (abs(gt)<=[90,180]).all()
    n=len(ids)
    print('sample',n,'creators',len(groups),'V37',frozen['version'])
    radii=np.array([1,25,200,750,2500])
    h={};coords={}
    for key,a in arms.items():
        pred=np.array([p or [np.nan,np.nan] for p in a['pos']])
        coords[key]=pred
        h[key]=(distance(pred,gt)[:,None]<=radii).astype(int)
        print(key,len(a['v']),len(a['n']),'invalid',np.isnan(pred[:,0]).sum(),
            h[key].sum(0),'acc',np.round(h[key].mean(0)*100,2))
    weights=np.random.default_rng(3701).multinomial(len(groups),np.full(len(groups),1/len(groups)),10000)
    denom=weights@np.bincount(index)
    for k in ['myopic','simple','c11alloc','c11','plan_c11','beforeN','beforeV','five','bare']:
        diff=h['full']-h[k]
        swaps=[len(set(arms['full'][s])-set(arms[k][s])) for s in ['v','n']]
        changed=~np.isclose(coords[k],coords['full'],rtol=0,atol=1.e-9,equal_nan=True).all(1)
        assert not diff[~changed].any()
        block=np.zeros((len(groups),5),int)
        np.add.at(block,index,diff)
        delta=100*(weights@block)/denom[:,None]
        lo,hi=np.percentile(delta,[2.5,97.5],axis=0)
        print('vs',k,'swaps',swaps,'moved',changed.sum(),'fixed',(diff>0).sum(0),
              'broken',(diff<0).sum(0),'net',diff.sum(0),'joint',np.all(delta>0,1).mean(),
              '95%pp',lo.round(2),hi.round(2))
    system=load(out/'system.json')
    print(system['host'],'load',round(system['load_s'],2),'gpus',len(system['devices']))
    active=0.
    for tag in ['B','C','G','pilot','planV','planN','controlV','controlN']:
        log=out/(tag+'.jsonl')
        meta=data['phases'][tag]
        assert hashlib.sha256(log.read_bytes()).hexdigest()==meta['sha']
        rows=[json.loads(line) for line in log.read_text().splitlines()]
        batch=[m for r in rows for m in r['metrics']]
        def total(key):return sum(m[key] for m in batch)
        wall=sum(r['wall_s'] for r in rows)
        assert abs(len([i for r in rows for i in r['indices']])-meta['n'])==0
        print(tag,meta['n'],'wall',round(wall,2),'engine',round(total('engine_s'),2),
              'requests',total('requests'),'outputs',total('outputs'),'tokens',total('input_tokens'),total('output_tokens'))
        if tag in frozen['phases']:active+=wall
    print('V37 batch wall',round(active,2),'s/image',round(active/n,3),
          'GPU-s/image',round(len(system['devices'])*active/n,3))
if __name__=='__main__':score()
