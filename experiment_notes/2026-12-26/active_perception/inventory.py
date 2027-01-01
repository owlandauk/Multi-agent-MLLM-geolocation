import os,json,hashlib,time
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('/srv/geo')
IMAGES={'im2gps3k':ROOT/'im2gps3k/im2gps3k_imgs','yfcc4k':ROOT/'yfcc4k/yfcc4k_b'}
def sha(data):return hashlib.sha256(data).hexdigest()
def save(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True))
    tmp.replace(p)
def scan(ds,rows):
    files={sha(p.stem.encode())[:20]:p for p in IMAGES[ds].glob('*.jpg')}
    assert rows.keys()<=files.keys()
    def info(k):
        p=files[k]
        with Image.open(p) as im: wh=im.size
        return dict(id=k,name=p.name,wh=wh,hyps=rows[k])
    with ThreadPoolExecutor(6) as pool:records=list(pool.map(info,rows))
    eligible=[r for r in records if max(r['wh'])>500]
    eligible.sort(key=lambda r:sha(('zoom43-v1/'+ds+'/'+r['id']).encode()))
    print(ds,len(records),'hires',len(eligible),flush=True)
    assert len(eligible)>=2000
    return eligible[:2000]
if __name__=='__main__':
    os.umask(0o077)
    data=json.loads(Path('hyp.json').read_text())
    out={ds:scan(ds,data[ds]) for ds in IMAGES}
    save(Path('manifest.json'),out)
    print(sha(Path('manifest.json').read_bytes()))
