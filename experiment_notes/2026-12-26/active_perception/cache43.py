"""Decode cached observations; scoring labels are kept separate from routing."""
from pathlib import Path
from types import SimpleNamespace as NS
import json,re,hashlib
import numpy as np
from worker import region,control
from inventory import sha
HERE=Path(__file__).resolve().parent
SAMPLE='51fef38d6a3d4d7642a1e116972a5b814e8b7bfbb8d184ecdd62558630d3cbb2'
RADII=np.array([1.,25.,200.,750.,2500.])
ARMS=('guided','random','full')
def geo(a,b):
    lat,lon=np.moveaxis(np.deg2rad(a),-1,0)
    y,x=np.moveaxis(np.deg2rad(b),-1,0)
    h=np.sin((lat-y)/2)**2+np.cos(lat)*np.cos(y)*np.sin((lon-x)/2)**2
    return 12742*np.arcsin(np.sqrt(np.clip(h,0,1)))
def hit(p,truth):
    return (geo(p,truth)[:,None]<=RADII).astype(np.int8)
def point(t):
    s=t.split('|')[0].replace('−','-')
    vals=re.findall(r'[-+]?\d+(?:\.\d+)?',s)
    if len(vals)!=2:return (np.nan,np.nan)
    a,b=map(float,vals)
    return (a,b) if abs(a)<=90 and abs(b)<=180 else (np.nan,np.nan)
def cue(t):
    match=re.search(r'\b(TEXT|ROAD|BUILDING|LANDSCAPE|NONE)\b',t.upper())
    return ['NONE','TEXT','ROAD','BUILDING','LANDSCAPE'].index(match[1]) if match else 0
def read(directory,partial=False):
    root=Path(directory)
    protocol=root/'protocol.json'
    pid=sha(protocol.read_bytes());params=json.loads(protocol.read_bytes())
    assert params['manifest']==SAMPLE==sha((HERE/'manifest.json').read_bytes())
    assert params['script']==sha((HERE/'worker.py').read_bytes())
    assert params['inventory']==sha((HERE/'inventory.py').read_bytes())
    done=root/'done.json'
    if not partial:
        end=json.loads(done.read_text())
        assert end['protocol']==pid and end['rows']==4000
    data={};cost={arm:0. for arm in ('plan',*ARMS)}
    for path in sorted(root.glob('[0-9]*.json')):
        buf=path.read_bytes()
        if not partial:assert sha(buf)==end['files'][path.name]
        q=json.loads(buf)
        assert q['protocol']==pid and int(path.stem)==len(data)
        stages=q['stages']
        for arm in cost:cost[arm]+=stages[arm]['wall_s']
        for i,k in enumerate(q['ids']):
            assert k not in data
            s=stages['plan']['raw'][i]
            assert stages['guided']['cells'][i]==region(s)
            assert stages['random']['cells'][i]==control(k)
            r={arm:point(stages[arm]['raw'][i]) for arm in ARMS}
            data[k]=dict(**r,cue=cue(s),valid_plan=bool(re.match(r'^\s*(?:cell\s*)?[1-9]\b',s,re.I)),same=region(s)==control(k))
    assert data and (partial or len(data)==4000)
    return data,{k:v/len(data) for k,v in cost.items()}

def dataset(ds,data):
    with np.load(HERE/(ds+'.npz')) as z:
        j=np.flatnonzero([i in data for i in z['ids']])
        records=[data[i] for i in z['ids'][j]]
        vis=NS(**{k:z[k][j] for k in ('initial','anchor','group','ids','mask','first')},i=np.arange(len(j)))
        paid=NS(branches=z['branches'][j],**{k:np.array([r[k] for r in records]) for k in records[0]})
        score=NS(gt=z['gt'][j],seven=z['seven'][j],eight=z['eight'][j])
        return vis,paid,score

def diagnostic(ds,vis,pay,score):
    y=hit(pay.branches[vis.i,vis.mask],score.gt)
    b=hit(pay.branches[:,0],score.gt)
    alt={a:hit(getattr(pay,a),score.gt) for a in ARMS}
    print(ds,len(y),'V43 hits',y.sum(0),'valid plan',pay.valid_plan.sum(),'same grid',pay.same.sum(),'cues',np.bincount(pay.cue,minlength=5))
    for a,h in alt.items():
        new=(h>y)&(alt['full']==0)&(alt['random']==0)
        print(a,'valid',np.isfinite(getattr(pay,a)[:,0]).sum(),'hits',h.sum(0),'fix/break',(h>y).sum(0),(h<y).sum(0),
              'vs BCG',(h>b).sum(0),'unique vs V43+full+random',new.sum(0) if a=='guided' else '-')
    miss=np.ones_like(y,bool)
    for m in range(4):miss&=hit(pay.branches[:,m],score.gt)==0
    print('outside all four V43 branches',[(a,(h*miss).sum(0).tolist()) for a,h in alt.items()],flush=True)
