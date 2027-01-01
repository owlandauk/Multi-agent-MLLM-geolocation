"""Only grouped hashes and indicators, no identifying text or image content."""
import csv,json,gzip,sys,hashlib
from pathlib import Path
from urllib.parse import urlparse
root=Path('../yfcc4k')
placeholder='6f38049c08670c05cf14fc02d1fbcc84d80fc91f8178c86c7cecb588cc1b6f88'
digest=lambda x: hashlib.sha256(x.encode()).hexdigest()[:20]
out={}
for ds in ('yfcc4k','yfcc26k'):
    folder=root/(ds+'_b')
    meta={}
    with (root/(ds+'_gps.csv')).open() as f:
        for record in csv.DictReader(f):
            pid=record['photo_id'].strip()
            url=urlparse(record.get('page_url','')).path.split('/')
            uid=url[2] if len(url)>3 and url[1]=='photos' else ''
            if uid:meta[pid]=digest(uid)
    d={}
    for path in folder.glob('*.jpg'):
        is_bad=path.stat().st_size==2051 and hashlib.sha256(path.read_bytes()).hexdigest()==placeholder
        d[digest(path.stem)]=[meta.get(path.stem),int(is_bad)]
    out[ds]=d
sys.stdout.buffer.write(gzip.compress(json.dumps(out).encode(),mtime=0))
