"""Small HD pilot. Separate cache, no labels, no baseline changes."""
import sys, os, json, time, random, platform, re
from pathlib import Path
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from inventory import IMAGES,sha,save
from worker import MODEL,request
from cache43 import SAMPLE,point
import numpy as np
STORE=HERE/'cache'
AGENTS=('sign','road','terrain','challenge')
TASKS={
 'sign': 'Read only public text directly visible on signs, storefronts or monuments. Ignore personal details. Transcribe the actual short string. Infer a location from that text and its language only. If no legible relevant text, reply NONE.',
 'road': 'Inspect only street infrastructure: lane markings, road sign shapes, traffic direction, utility poles and transit furniture. Identify a distinctive visible feature and infer location from it. If no diagnostic infrastructure is visible, reply NONE.',
 'terrain': 'Inspect landforms, coastlines, mountain silhouettes, climate and vegetation only. Identify a distinctive visible feature and infer a likely location from the natural environment. If the terrain is generic or not visible, reply NONE.'}
FMT=' Otherwise return only decimal coordinates followed by a vertical bar and your brief visible evidence. Format: latitude, longitude | evidence'
def alternatives(r):
    opts=list(r['hyps'])
    if int(sha(('order/'+r['id']).encode())[0],16)%2:opts.reverse()
    return opts
def prompt(a,r):
    if a!='challenge':return TASKS[a]+FMT
    opts=alternatives(r)
    return ('Try to refute these location hypotheses using a specific visible fact. '+
            ' '.join(f'{k}: {v}.' for k,v in zip('AB',opts))+
            ' Select a listed letter only if a visible fact specifically supports it over the alternatives. All guesses may be wrong. If ambiguous or contradicted return NONE. Otherwise output only the letter, a vertical bar and the distinguishing visual fact. Format: letter | evidence')
def decode(a,r,s):
    code,sep,clue=s.strip().partition('|')
    if not sep or clue.strip().strip('.').upper() in ('','UNKNOWN','NONE','N/A'):return None
    if a=='challenge':
        key=code.strip().upper()
        opts=alternatives(r)
        if key not in ('A','B') or 'AB'.index(key)>=len(opts):return None
        return opts['AB'.index(key)]
    v=point(code)
    return v if np.isfinite(v).all() else None
def sample():
    buf=(HERE.parent/'manifest.json').read_bytes()
    assert sha(buf)==SAMPLE
    m=json.loads(buf)
    jobs=[(d,m[d][j]) for j in range(108) for d in IMAGES]
    assert len({r['id'] for _,r in jobs})==216
    assert all(1<=len(r['hyps'])<=2 and max(r['wh'])>500 for _,r in jobs)
    return jobs
def main():
    import vllm,torch
    jobs=sample()
    n=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    assert platform.node().split('.')[0]=='geo-gpu44' and n==4
    STORE.mkdir(exist_ok=True)
    spec=dict(model=str(MODEL),config=sha((MODEL/'config.json').read_bytes()),manifest=SAMPLE,
             script=sha(Path(__file__).read_bytes()),torch=torch.__version__,vllm=vllm.__version__,
             devices=n,temperature=0,seed=43,batch=24,max_tokens=36,precision='float16',count=len(jobs))
    path=STORE/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==spec
    else:save(path,spec)
    pid=sha(path.read_bytes())
    engine=vllm.LLM(model=str(MODEL),dtype='float16',tensor_parallel_size=n,max_model_len=4096,
            max_num_seqs=24,gpu_memory_utilization=.86,enforce_eager=True,
            enable_prefix_caching=False,limit_mm_per_prompt={'image':1},seed=43,
            mm_processor_kwargs={'max_pixels':1003520})
    def generate(req):
        return engine.generate(req,vllm.SamplingParams(temperature=0,max_tokens=36),use_tqdm=False)
    generate([request(Image.new('RGB',(512,512)),prompt('road',{}))])
    files={}
    for j in range(0,len(jobs),24):
        rows=jobs[j:j+24]
        ids=[r['id'] for d,r in rows]
        dest=STORE/f'{j:05d}.json'
        if dest.exists():
            old=json.loads(dest.read_bytes())
            assert old['protocol']==pid and old['ids']==ids and set(old['stages'])==set(AGENTS)
        else:
            images=[]
            for d,r in rows:
                path=IMAGES[d]/r['name']
                assert sha(path.stem.encode())[:20]==r['id']
                with Image.open(path) as im:
                    assert list(im.size)==r['wh']
                    images.append(im.convert('RGB'))
            order=list(AGENTS)
            random.Random(44+j).shuffle(order)
            stages={}
            for a in order:
                t=time.monotonic()
                req=[request(im,prompt(a,r)) for im,(_,r) in zip(images,rows)]
                t1=time.monotonic()
                out=generate(req)
                t2=time.monotonic()
                assert len(out)==len(rows)
                stages[a]=dict(wall_s=t2-t,engine_s=t2-t1,raw=[o.outputs[0].text for o in out],
                       inputs=[len(o.prompt_token_ids) for o in out],tokens=[len(o.outputs[0].token_ids) for o in out])
            save(dest,dict(ids=ids,protocol=pid,stages=stages))
        files[dest.name]=sha(dest.read_bytes())
        print('cached',j+len(rows),flush=True)
    save(STORE/'done.json',dict(protocol=pid,rows=len(jobs),files=files))
if __name__=='__main__':main()
