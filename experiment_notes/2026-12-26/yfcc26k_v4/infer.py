"""Resume in deterministic chunks on the 44 FP16 fallback. No GT enters the prompts."""
import gc, hashlib, json, os, sys, time
from pathlib import Path
import torch, transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from PIL import Image

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
ROOT = HERE.parents[1]
SRC = HERE.parent / 'qwen3vl8b_20261220'
sys.path.insert(0,str(SRC))
import http_navig_runner as nav
import sample_n_runner as geo

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def log(*args):
    print(time.strftime('%FT%TZ',time.gmtime()),*args,flush=True)

def dataset():
    p=HERE.parent/'yfcc26k_bare_anchored_v2_test_20261211/rep_v3.json'
    rep=json.loads(p.read_bytes())
    ref=rep['inputs']['bare']
    assert digest(Path(ref['path']))==ref['sha256']
    rows=json.loads(Path(ref['path']).read_bytes())['records']
    assert len(rows)==len(set(str(r['photo_id']) for r in rows))==rep['n']==21423
    paths=[]
    for r in rows:
        photo=str(r['photo_id'])
        assert photo.isdigit()
        paths.append((photo, ROOT/'yfcc4k/yfcc26k_b'/(photo+'.jpg')))
    assert {p.name for _,p in paths}<=set(os.listdir(paths[0][1].parent))
    return paths, ref['sha256']

@torch.inference_mode()
def generate(batch,kind):
    images=[]
    for _,path in batch:
        with Image.open(path) as im: images.append(im.convert('RGB'))
    x=processor(text=[prompts[kind]]*len(batch),images=images,padding=True,return_tensors='pt').to('cuda:0')
    args=dict(max_new_tokens=220 if kind=='names' else 160,use_cache=True,do_sample=kind=='draw')
    if kind=='draw':
        args.update(temperature=1.,top_p=.95,top_k=0)
    result=model.generate(**x,**args)
    return processor.batch_decode(result[:,x.input_ids.shape[1]:],skip_special_tokens=True,
                                  clean_up_tokenization_spaces=False)

def safe(batch,kind):
    try:
        return generate(batch,kind)
    except torch.cuda.OutOfMemoryError:
        if len(batch)==1: raise
    gc.collect()
    torch.cuda.empty_cache()
    k=len(batch)//2
    return safe(batch[:k],kind)+safe(batch[k:],kind)

def point(raw):
    obj=nav.parse_location(raw)
    return [obj['latitude'],obj['longitude'],obj['country'],obj['city'],None]

def process(batch,offset):
    torch.manual_seed(261226+offset)
    greedy=safe(batch,'greedy')
    multi=[r for r in batch for _ in range(5)]
    samples=[]
    for start in range(0,len(multi),15):
        samples.extend(safe(multi[start:start+15],'draw'))
    places=safe(batch,'names')
    assert len(places)==len(greedy)==len(batch) and len(samples)==len(batch)*5
    output=[]
    for i,((photo,_),raw,name) in enumerate(zip(batch,greedy,places)):
        q=samples[i*5:i*5+5]
        naming=geo.parse_location(name)
        output.append(dict(photo_id=photo,T0=point(raw),Q=list(map(point,q)),
                           named=bool(naming['country'] or naming['city']),raw=[raw,*q,name]))
    return output

if __name__=='__main__':
    rows,sha=dataset()
    assert digest(SRC/'http_navig_runner.py').startswith('9518ebb1bcb6986c')
    assert digest(SRC/'sample_n_runner.py').startswith('65204a1f2aaf4e5d')
    weights=ROOT/'hf_cache_qwen3vl8b/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    processor=AutoProcessor.from_pretrained(weights,local_files_only=True)
    processor.tokenizer.padding_side='left'
    prompts={k:processor.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':v}]}],
                     tokenize=False,add_generation_prompt=True) for k,v in
                     [('greedy',nav.NAVIG_BASE_QUERY),('draw',nav.NAVIG_BASE_QUERY),('names',geo.PROMPT)]}
    step=12
    protocol=dict(engine='HF FP16',torch=torch.__version__,transformers=transformers.__version__,
                  model=weights.name,base_sha256=sha,script=digest(Path(__file__)),rows=len(rows),
                  prompts=prompts,chunk=step,seed=261226,temperature=1.0,top_p=.95,top_k=0,
                  n=5,max_tokens=160,greedy_geo_tokens=220)
    p=Path('protocol.json')
    if p.exists():assert json.loads(p.read_text())==protocol
    else:write(p,protocol)
    Path('chunks').mkdir(exist_ok=True)
    log('matched frozen sample',len(rows),'model load')
    assert torch.cuda.device_count()==4
    if min(torch.cuda.mem_get_info(i)[0] for i in range(4))<9*1024**3:
        sys.exit('Insufficient free GPU memory. Nothing loaded.')
    dev={'model.visual':0,'model.language_model.embed_tokens':0,
         'model.language_model.rotary_emb':0,'model.language_model.norm':3,'lm_head':3}
    dev.update({f'model.language_model.layers.{i}': 0 if i<4 else 1 if i<16 else 2 if i<28 else 3 for i in range(36)})
    model=Qwen3VLForConditionalGeneration.from_pretrained(weights,device_map=dev,dtype=torch.float16,
            local_files_only=True,attn_implementation='sdpa').eval()
    log('ready')
    valid=draws=named=0
    for i in range(0,len(rows),step):
        batch=rows[i:i+step]
        path=Path(f'chunks/{i:05}.json')
        result=json.loads(path.read_text()) if path.exists() else process(batch,i)
        assert [x['photo_id'] for x in result]==[x[0] for x in batch]
        assert all(len(x['Q'])==5 and len(x['raw'])==7 for x in result)
        valid+=sum(x['T0'][0] is not None for x in result)
        draws+=sum(p[0] is not None for x in result for p in x['Q'])
        named+=sum(x['named'] for x in result)
        done=i+len(batch)
        if i==0 or done%600==0 or done==len(rows):
            log('completed',done,'valid T0 / N5 / named',valid,draws,named)
        if (done==step and (valid<7 or draws<30)) or (done>=120 and (valid<done*.75 or draws<done*3)):
            raise RuntimeError('Abnormal coordinate parse rate')
        if not path.exists():write(path,result)
    write(Path('complete.json'),dict(rows=done,valid=valid,draws=draws,named=named,protocol=digest(p)))
    log('inference complete')
