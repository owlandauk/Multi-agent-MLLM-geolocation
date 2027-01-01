"""Frozen Qwen2.5-VL-7B. Each row is paid for once per arm, no scoring data here."""
import os,sys,subprocess,re,json,time,platform,random
from pathlib import Path
from PIL import Image
from inventory import ROOT,IMAGES,save,sha
os.umask(0o077)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',VLLM_NO_USAGE_STATS='1')
MODEL=ROOT/'models/qwen2.5-vl-7b'
CACHE=Path('cache')
PLAN="""Find one visible clue that best distinguishes these possible places: {}. The guesses can all be wrong. Prefer readable public signs, language, road markings or distinctive structures over generic scenery. Divide the image into a 3 by 3 grid, numbered 1 to 9, left to right then top to bottom. Output the cell number containing the most useful detail, then its type TEXT, ROAD, BUILDING, LANDSCAPE or NONE. No explanation. Example: 6 ROAD"""
READ="""Geolocate this photograph or detail of a photograph independently. Read visible public place signs, architecture, landscape and road clues. Estimate the most likely decimal latitude and longitude. Then give one short concrete visual clue or NONE. No explanation. Format: latitude, longitude | clue"""
def region(s):
    m=re.match(r'^\s*(?:cell\s*)?([1-9])\b',s,re.I)
    return int(m[1]) if m else 5
def control(k):return 1+int(sha(('random/'+k).encode())[:12],16)%9
def box(im,idx):
    # All nine windows are equal size and include context around the selected cell.
    w,h=im.size
    iw,ih=w//2,h//2
    x=round(((idx-1)%3)*(w-iw)/2);y=round(((idx-1)//3)*(h-ih)/2)
    return x,y,x+iw,y+ih
def crop(im,idx):
    return im.crop(box(im,idx)).resize(im.size,Image.Resampling.LANCZOS)
def request(im,text):
    return {'prompt':'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>'+text+'<|im_end|>\n<|im_start|>assistant\n','multi_modal_data':{'image':im}}
def main():
    import vllm,torch
    from vllm import SamplingParams
    manifest=json.loads(Path('manifest.json').read_text())
    assert all(len(manifest[k])==2000 for k in IMAGES)
    jobs=[(ds,manifest[ds][j]) for j in range(2000) for ds in IMAGES]
    ndev=len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    protocol=dict(weights=str(MODEL),config=sha((MODEL/'config.json').read_bytes()),manifest=sha(Path('manifest.json').read_bytes()),
                  script=sha(Path(__file__).read_bytes()),inventory=sha(Path('inventory.py').read_bytes()),
                  torch=torch.__version__,vllm=vllm.__version__,devices=ndev,temperature=0,seed=43,
                  max_pixels=1003520,read_tokens=36,plan_tokens=10,batch=24,precision='float16')
    CACHE.mkdir(exist_ok=True)
    spec=CACHE/'protocol.json'
    if spec.exists():assert json.loads(spec.read_text())==protocol
    else:save(spec,protocol)
    runid=sha(spec.read_bytes())
    print('loading',platform.node(),runid,flush=True)
    start=time.monotonic()
    engine=vllm.LLM(model=str(MODEL),dtype='float16',tensor_parallel_size=ndev,max_model_len=4096,
            max_num_seqs=24,gpu_memory_utilization=.86,enforce_eager=True,
            enable_prefix_caching=False,limit_mm_per_prompt={'image':1},seed=43,
            mm_processor_kwargs={'max_pixels':protocol['max_pixels']})
    def generate(reqs,n):
        return engine.generate(reqs,SamplingParams(temperature=0,max_tokens=n),use_tqdm=False)
    generate([request(Image.new('RGB',(512,512)),READ)],8)
    info=dict(load_s=time.monotonic()-start,host=platform.node(),gpu=subprocess.check_output(
        ['nvidia-smi','--query-gpu=index,name,driver_version','--format=csv'],text=True))
    save(CACHE/f'load_{int(time.time())}.json',info)
    print('ready',info,flush=True)
    def stage(task,images,rows,plan=None):
        t=time.monotonic()
        prompts=[];cells=[]
        for im,(_,r),k in zip(images,rows,range(len(rows))):
            clue=' versus '.join(r['hyps'])
            if len(r['hyps'])==1:clue+=' versus an alternative location'
            cell=region(plan[k]) if task=='guided' else control(r['id']) if task=='random' else 0
            cells.append(cell)
            prompts.append(request(crop(im,cell) if cell else im,PLAN.format(clue) if task=='plan' else READ))
        t1=time.monotonic()
        output=generate(prompts,protocol['plan_tokens' if task=='plan' else 'read_tokens'])
        t2=time.monotonic()
        assert len(rows)==len(output)
        return dict(wall_s=t2-t,engine_s=t2-t1,cells=cells,raw=[v.outputs[0].text for v in output],
                    inputs=[len(v.prompt_token_ids) for v in output],tokens=[len(v.outputs[0].token_ids) for v in output])
    for j in range(0,len(jobs),protocol['batch']):
        rows=jobs[j:j+protocol['batch']]
        ids=[r['id'] for _,r in rows]
        dest=CACHE/('%05d.json'%j)
        if dest.exists():
            old=json.loads(dest.read_bytes());assert old['ids']==ids and old['protocol']==runid
            continue
        images=[]
        for ds,r in rows:
            path=IMAGES[ds]/r['name']
            assert sha(path.stem.encode())[:20]==r['id'] and max(r['wh'])>500
            with Image.open(path) as im:
                assert list(im.size)==r['wh']
                images.append(im.convert('RGB'))
        stages={'plan':stage('plan',images,rows)}
        order=['guided','random','full']
        random.Random(43+j).shuffle(order)
        for task in order:stages[task]=stage(task,images,rows,stages['plan']['raw'])
        assert stages['guided']['inputs']==stages['random']['inputs']==stages['full']['inputs']
        save(dest,dict(ids=ids,stages=stages,protocol=runid))
        if j%240==0:print('cached',j+len(rows),int(time.monotonic()-start),'seconds',flush=True)
    files=sorted(CACHE.glob('[0-9]*.json'))
    save(CACHE/'done.json',dict(protocol=runid,rows=len(jobs),files={f.name:sha(f.read_bytes()) for f in files}))
    print('done',len(jobs),flush=True)
if __name__=='__main__':main()
