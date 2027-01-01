"""Freeze V43 before active perception, including replay files used and predictions."""
import hashlib,io,json,sys,zipfile,os
from pathlib import Path
BASE=Path(__file__).resolve().parent
LAB=BASE.parent
ROOT=LAB.parents[1]
POST=LAB/'probability_loop/transfer_validation/budget/value/pure7/loop9/calibration/stop37/robust/posterior'
sys.path.insert(0,str(POST))
ARCHIVE=BASE/'frozen_v43.zip'
EXPECTED=[[345,1099,1559,2102,2509],[279,857,1482,2438,3244],[1479,4663,7713,12018,15676],[105,354,579,910,1199]]
def sha(data):return hashlib.sha256(data).hexdigest()

def verify():
    with zipfile.ZipFile(ARCHIVE) as z:
        for path,h in json.loads(z.read('checksums.json')).items():
            if sha(z.read(path))!=h:raise RuntimeError(path)
    print('V43',sha(ARCHIVE.read_bytes()),ARCHIVE.stat().st_size,flush=True)

def freeze():
    if ARCHIVE.exists():return verify()
    files=set()
    def track(event,args):
        if event=='open' and isinstance(args[0],str) and args[0].endswith(('.npz','.gz','.json','.npy','.csv')):
            path=Path(args[0]).resolve()
            if path.is_relative_to(LAB) and path.is_file():files.add(path)
    sys.addaudithook(track)
    from final43 import sets,source,controls42,candidate,coordinates,hits,budget,np
    outputs={}
    for ds,target in zip(sets,EXPECTED):
        b,_=source(ds)
        c=candidate(ds)
        a,o=controls42(ds,c)
        m=a['plan']
        q=coordinates(ds,m)
        h=hits(ds,q)
        assert h.sum(0).tolist()==target
        print(ds,budget(m),h.sum(0),flush=True)
        stream=io.BytesIO()
        np.savez_compressed(stream,mask=m,first=o,tie=b.tie,position=q,hit=h,pilot=c.pilot,group=b.group)
        outputs['predictions/'+ds+'.npz']=stream.getvalue()
    for module in list(sys.modules.values()):
        p=getattr(module,'__file__',None)
        if p and p.endswith('.py') and Path(p).resolve().is_relative_to(ROOT):files.add(Path(p).resolve())
    for name in ['im2gps3k','yfcc4k']:files.add(LAB/(name+'.json'))
    files.add(LAB/'.replay_cache/geo_research_dec26/replay.json.gz')
    for p in sorted(files):
        if 'osv' in p.name.lower():raise ValueError(p)
        outputs[str(p.relative_to(ROOT))]=p.read_bytes()
    outputs['protocol.json']=json.dumps(dict(policy='final43.candidate',wide=True,seed=None,expected=EXPECTED,python=sys.version,numpy=np.__version__)).encode()
    checks={k:sha(v) for k,v in outputs.items()}
    tmp=ARCHIVE.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in outputs.items():z.writestr(k,v)
        z.writestr('checksums.json',json.dumps(checks,sort_keys=True))
    os.link(tmp,ARCHIVE)
    tmp.unlink()
    ARCHIVE.chmod(0o444)
    verify()
if __name__=='__main__':freeze()
