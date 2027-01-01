"""One real GPU inference stream. No labels or held-out responses in the worker."""
import os,sys,time,json,subprocess,hashlib,platform
from pathlib import Path
from PIL import Image
BASE=Path('/srv/geo')
P=BASE/'geo_v6b_ab60261/geo_pipeline'
MODEL=BASE/'models/qwen2.5-vl-7b'
sys.path[:0]=[str(P),str(BASE/'experiments/yfcc26k_bare_baselines_20261202')]
os.environ.update(MLLM_BACKEND='vllm',MODEL_PATH=str(MODEL),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WEB_SEARCH_ENABLED='0',IMAGE_SEARCH_ENABLED='0',RETRIEVAL_PRIOR_ENABLED='0',TOKENIZERS_PARALLELISM='false',VLLM_NO_USAGE_STATS='1')
os.umask(0o077)
def atomic(path,x):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(x,default=lambda v:v.item(),ensure_ascii=False))
    tmp.replace(path)
def run():
    from http_navig_runner import NAVIG_BASE_QUERY
    from models.mllm_client import _VLLMClient
    from pipeline import GeoPipeline,_georeasoner_country_prompt
    import vllm
    from vllm import SamplingParams
    ids=json.loads(Path('osv_ready.json').read_text())
    assert len(set(ids))==len(ids)==256
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    device_count=len(devices)
    out=Path('stream');out.mkdir(exist_ok=True)
    t0=time.perf_counter()
    engine=vllm.LLM(model=str(MODEL),dtype='float16',tensor_parallel_size=device_count,max_model_len=4096,
            max_num_seqs=24,gpu_memory_utilization=.86,enforce_eager=True,
            enable_prefix_caching=False,limit_mm_per_prompt={'image':1},seed=73,
            mm_processor_kwargs={'max_pixels':1003520})
    class Counter:
        def generate(self,prompts,sp):
            start=time.perf_counter()
            result=engine.generate(prompts,sp,use_tqdm=False)
            self.log.append(dict(engine_s=time.perf_counter()-start,requests=len(prompts),
                outputs=sum(len(q.outputs) for q in result),
                input_tokens=sum(len(q.prompt_token_ids) for q in result),
                output_tokens=sum(len(v.token_ids) for q in result for v in q.outputs)))
            assert len(result)==len(prompts) and all(q.outputs for q in result)
            return result
    client=_VLLMClient.__new__(_VLLMClient)
    client.llm=counter=Counter()
    client.tokenizer=engine.get_tokenizer()
    client._SamplingParams=SamplingParams
    pipe=GeoPipeline(client)
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    info=dict(vllm=vllm.__version__,host=platform.node(),devices=devices,model=str(MODEL),load_s=time.perf_counter()-t0,
              gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,driver_version','--format=csv'],text=True),
              hashes={str(k):digest(k) for k in [P/'pipeline.py',P/'config.py',P/'models/mllm_client.py',MODEL/'config.json',Path(__file__)]})
    atomic(out/'system.json',info)
    print('engine loaded',info,flush=True)
    def measure(task,items):
        start=time.perf_counter()
        ims=[]
        for i in items:
            with Image.open(Path('osv')/(ids[i]+'.jpg')) as im:
                ims.append(im.convert('RGB'))
        counter.log=[]
        if task=='V':
            values=pipe.predict_batch(ims)
            assert all(not x.get('error') for x in values),values
        else:
            if task in ('B','C'):
                prompts=[[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':NAVIG_BASE_QUERY}]}] for im in ims]
                opts={'max_new_tokens':160}
            else:
                prompts=[_georeasoner_country_prompt(im) for im in ims]
                opts={}
            if task in ('C','N'):
                values=client.batch_sample_n(prompts,n=5,temperature=1.,**opts)
                assert all(len(x)==5 for x in values)
            else:values=client.batch_generate(prompts,**opts)
        assert len(values)==len(items) and counter.log
        return dict(indices=items,answers=values,wall_s=time.perf_counter()-start,metrics=counter.log)
    # Synthetic warmup, never used for scoring or selection.
    counter.log=[]
    client.generate(_georeasoner_country_prompt(Image.new('RGB',(512,512))),max_new_tokens=8)
    seen={k:set() for k in 'BCGVN'}
    def stage(tag,task,items):
        assert len(set(items))==len(items) and set(items)<=set(range(len(ids)))
        assert not seen[task].intersection(items)
        seen[task].update(items)
        log=out/(tag+'.jsonl')
        done=[]
        if log.exists():
            for line in log.read_text().splitlines():done.extend(json.loads(line)['indices'])
        assert done==items[:len(done)]
        batch=12 if task in ('B','G') else 8
        print('start',tag,len(items),time.ctime(),flush=True)
        with log.open('a') as f:
            for j in range(len(done),len(items),batch):
                row=measure(task,items[j:j+batch])
                f.write(json.dumps(row,default=lambda x:x.item())+'\n');f.flush()
        atomic(out/(tag+'.done'),dict(task=task,n=len(items),sha=digest(log)))
        print('finished',tag,time.ctime(),flush=True)
    for task in 'BCG':stage(task,task,list(range(len(ids))))
    for tag in ['pilot','planV','planN','controlV','controlN']:
        job=out/(tag+'.request')
        deadline=time.monotonic()+1200
        while not job.exists():
            if (out/'stop').exists():return
            if time.monotonic()>deadline:raise RuntimeError('controller deadline '+tag)
            time.sleep(4)
        stage(tag,'V' if tag=='pilot' else tag[-1],json.loads(job.read_text()))
    print('stream complete',flush=True)
if __name__=='__main__':run()
