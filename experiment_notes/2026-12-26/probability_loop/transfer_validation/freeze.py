"""One-time snapshot of the incumbent. Refuses replacement and checks input drift."""
import hashlib, json, zipfile, time, os, sys
from pathlib import Path
from dataclasses import asdict
D=Path(__file__).resolve().parent
P=D.parent
ROOT=P.parents[2]
SRC=P/'correction_gain'
sys.path.insert(0,str(SRC))
from sequential_gain import REGIONAL
from paired_policy import QUOTAS
from evidence import TEMP
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
bundle=D/'regional_v1.zip'
manifest=D/'frozen.json'
def verify():
    doc=json.loads(manifest.read_text())
    assert sha(bundle)==doc['archive_sha256']
    assert doc['strategy']==asdict(REGIONAL)
    assert doc['budgets']=={k:list(v) for k,v in QUOTAS.items()}
    for key,h in doc['sources'].items():
        assert sha(ROOT/key)==h,key
    for name,h in doc['inputs'].items():
        assert sha(TEMP/name)==h,name
    return doc
def snapshot():
    paths=set()
    for folder in (P,SRC,P/'routing_followup',P/'observation_control',P/'evidential_control',P.parent/'offline_v4'):
        paths.update(folder.glob('*.py'))
        paths.update(folder.glob('*lock*.json'))
    paths.update([SRC/'regional_check.json',SRC/'subgroups.json',P.parent/'offline_v4'/'freeze.json',
        P.parent/'offline_v4'/'supplement.json',P/'observation_control'/'dev_observation.csv',
        P/'observation_control'/'dev_routing.csv'])
    for name in ('select_anchor_gate.py','country_aliases.py'):
        paths.add(ROOT/'cvhci/geo_pipeline'/name)
    archives={p.name:sha(p) for p in TEMP.glob('*.gz') if p.name in ('replay.json.gz','hypotheses.gz','extra_t0.gz','author.gz')}
    assert len(archives)==4
    cached=[*(P/'evidential_control').glob('*_cache.npz'),*(P/'observation_control').glob('*_extra.npz'),
            ROOT/'cvhci/Dataset/yfcc4k/yfcc4k.txt']
    data=dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),strategy=asdict(REGIONAL),
        entry='workflow.batch(..., strategy=sequential_gain.REGIONAL)',budgets=QUOTAS,
        n={'im2gps3k':2997,'yfcc4k':4536,'yfcc26k':21423},radii_km=[1,25,200,750,2500],
        old_archives='exploratory',resampling='paired photographer blocks, both branch quotas reallocated',
        new_data=dict(v_rate='26060/28956',x_rate='16183/28956',rule='round, cap at eligible count'),
        sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths.union(cached))},inputs=archives)
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(paths):z.write(p,str(p.relative_to(ROOT)))
        z.writestr('settings.json',json.dumps(data,indent=2))
    data['archive_sha256']=sha(bundle)
    with manifest.open('x') as out:json.dump(data,out,indent=2)
    for p in (manifest,bundle):p.chmod(0o444)
if __name__=='__main__':
    if not manifest.exists():snapshot()
    print(verify()['archive_sha256'])

