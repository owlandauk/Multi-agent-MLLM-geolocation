from pathlib import Path
import gzip,json,hashlib,sys
ans={}
for backend,folder,suffix in [('bf16','qwen3vl8b_20261220',''),('fp16','q3_t0_44_20261226','_hf_fp16')]:
 for ds,n in [('im2gps3k',2997),('yfcc4k',4536)]:
  path=Path(folder)/f'{ds}_navig_q3vl8b_t0{suffix}.json'
  if not path.exists():continue
  b=path.read_bytes()
  d=json.loads(b)
  if d['completed']!=n or d['request_failures'] or d['total']!=n:continue
  r={hashlib.sha256(str(x['photo_id']).encode()).hexdigest()[:20]:[x['gt_lat'],x['gt_lon'],x.get('pred_lat'),x.get('pred_lon'),x.get('pred_country'),x.get('pred_city'),None] for x in d['records']}
  assert len(r)==n and d['temperature']==0
  ans.setdefault(backend,{})[ds]=dict(rows=r,sha=hashlib.sha256(b).hexdigest())
sys.stdout.buffer.write(gzip.compress(json.dumps(ans).encode()))
