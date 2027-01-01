"""One-shot archive of the incumbent, its results and available replay digests."""
import sys, json, zipfile, hashlib, datetime
from pathlib import Path
import correlated_inference, correlated_check, correlated_audit, correlated_stress, correlated_boot
from correlated_eval import ROOT, OUT, ARMS, COMB

here=Path(__file__).resolve().parent
project=here.parents[4]
bundle=here/'correlated_v1.zip'
lock=here/'correlated_v1.lock.json'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def files():
    src={p for module in list(sys.modules.values()) if getattr(module,'__file__',None)
        for p in (Path(module.__file__).resolve(),) if project in p.parents and p.suffix=='.py'}
    src.update(here/f for f in ('cross_cache.py','restore_cross.py','additional26.py','prepare.py','q3_part.py','q3_direct.py','extract_cross26.py'))
    src.update(OUT.glob('*/*.json'))
    return sorted(src)

def snapshot():
    assert not bundle.exists() and not lock.exists()
    paths=files()
    inputs=sorted(p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ('.npz','.gz'))
    inputs+=sorted((ROOT.parent/'geo_research_dec26').glob('*.gz'))
    m=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        policy='correlated_inference.predict',keep=.45,arms=ARMS,
        radii=[1,25,200,750,2500],combos=COMB,bootstrap=[4000,30001228],
        stress=[2000,6432182],single=[1000,128462],
        files={str(p.relative_to(project)):sha(p) for p in paths},
        inputs={str(p.relative_to(project)):sha(p) for p in inputs})
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(project)))
        z.writestr('manifest.json',json.dumps(m,indent=2))
    with lock.open('x') as out:json.dump(dict(sha256=sha(bundle),manifest=m),out,indent=2)
    for p in (bundle,lock):p.chmod(0o444)

def verify():
    doc=json.loads(lock.read_text())
    assert sha(bundle)==doc['sha256']
    with zipfile.ZipFile(bundle) as z:
        meta=json.loads(z.read('manifest.json'))
        assert meta==doc['manifest'] and z.testzip() is None
        for key,d in meta['files'].items():assert hashlib.sha256(z.read(key)).hexdigest()==sha(project/key)==d,key
        for key,d in meta['inputs'].items():assert sha(project/key)==d,key
    print(len(meta['files']),len(meta['inputs']),doc['sha256'])

if __name__=='__main__':
    if not lock.exists():snapshot()
    verify()
