"""Validate OSV5M test metadata. Sample on image ID and sequence only, without labels."""
import sys,csv,hashlib,io,json
from pathlib import Path
src='cff33609b56b54d8743b7ee7a416eb8433e9a681'
expected='50c1226ece0cf2dd22f1047b495c18fdae61fba5626345967e6afce3390fadfc'
raw=sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError(f'Bad metadata file ({len(raw)} bytes)')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
chosen={}
n=0
for row in csv.DictReader(io.TextIOWrapper(io.BytesIO(raw),encoding='utf-8-sig')):
    n+=1
    image=row['id'].strip()
    seq=row['sequence'].strip()
    author=row['creator_id'].strip()
    if not (image and seq and author):continue
    order=digest('regional-v1-osv5m/'+image)
    if seq not in chosen or order<chosen[seq][0]:
        chosen[seq]=(order,image,digest('author/'+author)[:20])
samples=sorted(chosen.values())[:3000]
assert len(samples)==3000
obj=dict(source='osv5m/osv5m',revision=src,split='test',sha256=expected,available=n,
         sequences=len(chosen),creators=len({x[2] for x in samples}),
         rule='one image per sequence, lowest SHA256 of regional-v1-osv5m/ + image id',
         quotas={'V':round(3000*26060/28956),'X_max':round(3000*16183/28956)},
         rows=[dict(image_id=x,group=a) for _,x,a in samples])
dest=Path(__file__).with_name('osv5m_test_3000.json')
if dest.exists():assert obj==json.loads(dest.read_text())
else:dest.write_text(json.dumps(obj))
print(n,len(chosen),len(samples),obj['creators'],obj['quotas'])
