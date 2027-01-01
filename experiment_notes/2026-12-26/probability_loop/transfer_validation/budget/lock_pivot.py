"""One-time, read-only snapshot of the pivot branch, with input checksums."""
from pathlib import Path
import sys,json,hashlib,zipfile,os
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from freeze import verify,ROOT
from cross_base import DIR,DS,COMB
bundle=D/'pivot_v1.zip'
lock=D/'pivot_v1.lock.json'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    verify()
    meta=json.loads(lock.read_text())
    assert sha(bundle)==meta['sha256']
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        assert json.loads(z.read('pivot.json'))==meta['settings']
        for k,h in meta['settings']['files'].items():
            assert sha(ROOT/k)==h and hashlib.sha256(z.read(k)).hexdigest()==h,k
    for k,h in meta['settings']['inputs'].items():assert sha(DIR/k)==h,k
    print(meta['sha256'])
def snapshot():
    verify()
    files=[*D.glob('*.py'),*D.glob('pivot_*.json'),*D.parent.glob('*.py'),D.parent/'regional_v1.zip',D.parent/'frozen.json']
    inputs=[DIR/(ds+'_cross'+c+'.npz') for ds in DS[:3] for c in COMB]
    inputs.extend([DIR/'q3_y26.gz']+[DIR/(ds+'.npz') for ds in DS])
    settings=dict(policy='cross_inference.predict',mode='pivot',terminal='both',keep=.45,combos=COMB,
                  paired_seed=30001228,repetitions=4000,thresholds=[1,25,200,750,2500],
                  sources=['7B greedy + two samples','Qwen3-VL-8B three samples'],
                  counts={ds:{k:v for k,v in json.loads((D/('pivot_'+ds+'.json')).read_text())['345'].items() if k in ('n','X','V','N')} for ds in DS},
                  files={str(f.relative_to(ROOT)):sha(f) for f in sorted(files)},inputs={f.name:sha(f) for f in inputs})
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,str(f.relative_to(ROOT)))
        z.writestr('pivot.json',json.dumps(settings,indent=1))
    with lock.open('x') as out:json.dump(dict(settings=settings,sha256=sha(bundle)),out,indent=1)
    for f in (lock,bundle):f.chmod(0o444)
if __name__=='__main__':
    if not lock.exists():snapshot()
    check()
