"""Turing fallback only. Keep these records separate from BF16/vLLM runs."""
import csv, fcntl, hashlib, json, os, sys, time
from pathlib import Path
src = Path('../qwen3vl8b_20261220').resolve()
sys.path.insert(0,str(src))
import http_navig_runner as nav
lock = open('fp16.lock','a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
import torch, transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from PIL import Image
root = Path('/srv/geo')
model_path = root/'hf_cache_qwen3vl8b/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
def log(*msg):
    print(time.strftime('%FT%TZ',time.gmtime()),*msg,flush=True)
def primary_started():
    chain=src/'chain_recovery.log'
    return chain.exists() and ('START_VLLM' in chain.read_text() or 'ALL_DONE_VERIFIED' in chain.read_text())

if primary_started():
    sys.exit('BF16 server already starting, skip fallback')
assert hashlib.sha256((src/'http_navig_runner.py').read_bytes()).hexdigest().startswith('9518ebb1bcb6986c')
assert torch.cuda.device_count()==4
assert min(torch.cuda.mem_get_info(i)[0] for i in range(4))>9*1024**3
log('loading',transformers.__version__,torch.__version__,model_path)
proc=AutoProcessor.from_pretrained(model_path,local_files_only=True)
proc.tokenizer.padding_side='left'
dev={'model.visual':0,'model.language_model.embed_tokens':0,
     'model.language_model.rotary_emb':0,'model.language_model.norm':3,'lm_head':3}
dev.update({f'model.language_model.layers.{i}': 0 if i<4 else 1 if i<16 else 2 if i<28 else 3 for i in range(36)})
model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,device_map=dev,dtype=torch.float16,
        local_files_only=True,attn_implementation='sdpa').eval()
prompt=proc.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':nav.NAVIG_BASE_QUERY}]}],
                                tokenize=False,add_generation_prompt=True)
metadata=dict(backend='transformers',version=transformers.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
              dtype='float16',revision=model_path.name,greedy=True,max_new_tokens=160,prompt=prompt)
Path('protocol.json').write_text(json.dumps(metadata,indent=2))
log('ready')

@torch.inference_mode()
def generate(batch):
    images=[]
    for row in batch:
        with Image.open(row['image_path']) as im:
            images.append(im.convert('RGB'))
    x=proc(text=[prompt]*len(images),images=images,padding=True,return_tensors='pt').to('cuda:0')
    generated=model.generate(**x,do_sample=False,max_new_tokens=160,use_cache=True)
    return proc.batch_decode(generated[:,x.input_ids.shape[1]:],skip_special_tokens=True,
                             clean_up_tokenization_spaces=False)

def batch_run(batch):
    try:
        return generate(batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1: raise
    torch.cuda.empty_cache()
    mid=len(batch)//2
    return batch_run(batch[:mid])+batch_run(batch[mid:])

def predict(ds,img_dir,n):
    gps=root/ds/(ds+'_gps.csv')
    rows=nav.load_dataset(root/ds/img_dir,gps)
    gt={r['photo_id']:(r['gt_lat'],r['gt_lon']) for r in rows}
    assert len(rows)==len(gt)==n
    path=Path(ds+'_navig_q3vl8b_t0_hf_fp16.json')
    prev=nav.load_existing(path)
    assert all(gt[i]==(r['gt_lat'],r['gt_lon']) and r['error'] is None for i,r in prev.items())
    todo=[r for r in rows if r['photo_id'] not in prev]
    log(ds,'pending',len(todo))
    for j in range(0,len(todo),12):
        if primary_started():
            log('BF16 startup detected, yielding to reference evaluation')
            sys.exit(0)
        batch=todo[j:j+12]
        answers=batch_run(batch)
        assert len(answers)==len(batch)
        for row,raw in zip(batch,answers):
            p=nav.parse_location(raw)
            i=row['photo_id']
            dist=None if p['latitude'] is None else nav.haversine(*gt[i],p['latitude'],p['longitude'])
            prev[i]=dict(photo_id=i,gt_lat=gt[i][0],gt_lon=gt[i][1],pred_country=p['country'],pred_city=p['city'],
                         pred_lat=p['latitude'],pred_lon=p['longitude'],dist_km=dist,parsed=dist is not None,
                         raw_response=raw,error=None)
        if j==0 or j%60==0 or len(prev)==n:
            nav.write_checkpoint(path,rows,prev)
            log(ds,len(prev),'valid',sum(r['parsed'] for r in prev.values()),'of',n)
        if j==0 and len(batch)>=8 and sum(prev[r['photo_id']]['parsed'] for r in batch)<len(batch)*0.7:
            raise RuntimeError('Smoke test produced too few valid predictions')
        if len(prev)>=120 and sum(r['parsed'] for r in prev.values())<len(prev)*0.80:
            raise RuntimeError('Low parse rate, inspect FP16 run')
    data=json.loads(path.read_text())
    assert len(prev)==n and data['request_failures']==0 and data['completed']==n
    log(ds,'complete',data['summary_full_denominator'])

predict('im2gps3k','im2gps3k_imgs',2997)
predict('yfcc4k','yfcc4k_b',4536)
log('HF_FP16_VERIFIED')

