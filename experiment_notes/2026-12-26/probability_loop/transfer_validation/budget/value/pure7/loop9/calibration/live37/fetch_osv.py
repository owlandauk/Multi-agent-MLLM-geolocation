"""Read verified OSV5M test metadata and fetch fixed sequence sample via ZIP range reads."""
import requests,zipfile,io,csv,json,hashlib,time,concurrent.futures,sys,os
from pathlib import Path
from PIL import Image
os.umask(0o077)
spec=json.loads(Path('osv5m_test_3000.json').read_text())
base='https://huggingface.co/datasets/osv5m/osv5m/resolve/'+spec['revision']+'/'
count=int(sys.argv[1])
wanted={r['image_id']:r['group'] for r in spec['rows'][:count]}
dest=Path('osv');dest.mkdir(exist_ok=True)
def get(url,start=None,end=None):
    for attempt in range(5):
        try:
            headers={'Range':f'bytes={start}-{end}'} if start is not None else {}
            with requests.get(url,headers=headers,stream=True,timeout=60) as res:
                if headers and (res.status_code!=206 or not res.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/')):raise ValueError((res.status_code,start,end))
                res.raise_for_status()
                return res.content
        except Exception as e:
            if attempt==4:raise RuntimeError('fetch failed',url.split('/')[-1],start,end,type(e).__name__) from None
            time.sleep(2**attempt)
csvfile=Path('test.csv')
if not csvfile.exists():
    raw=get(base+'test.csv')
    assert hashlib.sha256(raw).hexdigest()==spec['sha256']
    csvfile.write_bytes(raw)
assert hashlib.sha256(csvfile.read_bytes()).hexdigest()==spec['sha256']
truth={}
with csvfile.open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        i=row['id'].strip()
        if i not in wanted:continue
        assert hashlib.sha256(('author/'+row['creator_id'].strip()).encode()).hexdigest()[:20]==wanted[i]
        truth[i]=[float(row['latitude']),float(row['longitude'])]
assert set(truth)==set(wanted)
Path('osv_truth.json').write_text(json.dumps(truth))
print('verified metadata',len(truth),flush=True)
class Archive(io.RawIOBase):
    def __init__(self,num,size):
        self.pos=0;self.size=size;self.url=base+f'images/test/{num:02}.zip'
        self.tail=get(self.url,size-8000000,size-1)
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,self.size][whence]+offset
        return self.pos
    def read(self,n=-1):
        start=self.pos
        self.pos=min(self.size,start+n) if n>=0 else self.size
        if start>=self.size-len(self.tail):return self.tail[start-self.size:self.pos-self.size if self.pos<self.size else None]
        return get(self.url,start,self.pos-1)
def fetch(task):
    url,zi,i=task
    path=dest/(i+'.jpg')
    if not path.exists():
        buf=get(url,zi.header_offset,zi.header_offset+zi.compress_size+256)
        import struct,zlib
        assert buf[:4]==b'PK\x03\x04'
        start=30+sum(struct.unpack_from('<HH',buf,26))
        raw=buf[start:start+zi.compress_size]
        if zi.compress_type==8:raw=zlib.decompress(raw,-15)
        assert zlib.crc32(raw)==zi.CRC
        Image.open(io.BytesIO(raw)).verify()
        path.write_bytes(raw)
    return i
found=set()
for num,size in enumerate([2251257459,2239571110,2236820013,2246080815,453288134]):
    arc=Archive(num,size)
    with zipfile.ZipFile(arc) as z:
        jobs=[(arc.url,zi,Path(zi.filename).stem) for zi in z.infolist() if Path(zi.filename).stem in wanted]
    print('shard',num,len(jobs),flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        found.update(pool.map(fetch,jobs))
assert found==set(wanted)
Path('osv_ready.json').write_text(json.dumps(list(wanted)))
print('ready',len(found),len(set(wanted.values())),flush=True)
