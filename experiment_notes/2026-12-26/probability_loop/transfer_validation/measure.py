"""Warm, single-GPU, single-image branch timing on replayed call masks. No API calls."""
from pathlib import Path
import os,sys,time,json,csv,hashlib,platform,inspect
from PIL import Image
BASE=Path('/srv/geo')
D=Path(__file__).resolve().parent
P=BASE/'geo_v6b_ab60261/geo_pipeline'
sys.path[:0]=[str(P),str(BASE/'experiments/yfcc26k_bare_baselines_20261202')]
os.environ.update(MLLM_BACKEND='vllm',VLLM_TP='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
    WEB_SEARCH_ENABLED='0',IMAGE_SEARCH_ENABLED='0',RETRIEVAL_PRIOR_ENABLED='0')
def cohort():
    plan=json.loads((D/'pilot.json').read_text())
    ids=set([p['key'] for p in plan['rows']]+plan['warm'])
    paths={}
    with (BASE/'yfcc4k/yfcc26k_gps.csv').open() as f:
        for record in csv.DictReader(f):
            pid=record['photo_id'].strip()
            key=hashlib.sha256(pid.encode()).hexdigest()[:20]
            if key in ids:paths[key]=BASE/'yfcc4k/yfcc26k_b'/(pid+'.jpg')
    assert set(paths)==ids
    for p in paths.values():
        with Image.open(p) as im:im.verify()
    return plan,paths

def run(size):
    plan,paths=cohort()
    from http_navig_runner import NAVIG_BASE_QUERY
    from models.mllm_client import _VLLMClient
    from pipeline import GeoPipeline,_georeasoner_country_prompt
    import vllm
    from vllm import SamplingParams
    assert len(plan['rows'])==64 and abs(sum(p['weight'] for p in plan['rows'])-1)<1e-8
    print('preflight OK',len(paths),size,vllm.__version__,flush=True)
    if size=='check':return
    assert size in ('7b','32b')
    dtype='float16' if size=='7b' else 'bfloat16'
    model=BASE/'models'/('qwen2.5-vl-'+size)
    os.environ['MODEL_PATH']=str(model)
    client=_VLLMClient.__new__(_VLLMClient)
    client._SamplingParams=SamplingParams
    engine=vllm.LLM(model=str(model),dtype=dtype,tensor_parallel_size=1,max_model_len=8192,
          enable_prefix_caching=False,max_num_seqs=16,limit_mm_per_prompt={'image':1},
          gpu_memory_utilization=.55 if size=='7b' else .90,enforce_eager=True,seed=73)
    client.tokenizer=engine.get_tokenizer()
    class Count:
        def generate(self,prompts,sp):
            t=time.perf_counter()
            out=engine.generate(prompts,sp,use_tqdm=False)
            self.seconds+=time.perf_counter()-t
            self.calls+=len(prompts)
            self.tokens+=sum(len(o.token_ids) for a in out for o in a.outputs)
            assert len(out)==len(prompts) and all(a.outputs for a in out)
            return out
    counter=Count()
    client.llm=counter
    pipeline=GeoPipeline(client) if size=='7b' else None
    def measure(im,task):
        nav=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':NAVIG_BASE_QUERY}]}]
        counter.tokens=counter.calls=0
        counter.seconds=0.
        start=time.perf_counter()
        if task in ('B','X'):client.generate(nav,max_new_tokens=160)
        elif task=='C':client.sample_n(nav,n=5,temperature=1.,max_new_tokens=160)
        elif task=='G':client.generate(_georeasoner_country_prompt(im))
        elif task=='N':client.sample_n(_georeasoner_country_prompt(im),n=5,temperature=1.)
        elif task=='V':
            prediction=pipeline.predict_batch([im])
            assert len(prediction)==1 and not prediction[0].get('error')
        else:raise KeyError(task)
        elapsed=time.perf_counter()-start
        assert counter.tokens and counter.calls
        return dict(wall=elapsed,engine=counter.seconds,tokens=counter.tokens,calls=counter.calls)
    def load(k):
        with Image.open(paths[k]) as im:return im.convert('RGB')
    for key in plan['warm']:
        im=load(key)
        for tag in ('BCGNV' if size=='7b' else 'X'):measure(im,tag)
    dest=D/(size+'.jsonl')
    done={json.loads(line)['key'] for line in dest.read_text().splitlines()} if dest.exists() else set()
    with dest.open('a') as f:
        for r in plan['rows']:
            if r['key'] in done:continue
            im=load(r['key'])
            tasks=('BCGV'+('N' if r['N'] else '')) if size=='7b' else 'X'
            z={k:measure(im,k) for k in tasks}
            f.write(json.dumps(dict(key=r['key'],timing=z,dtype=dtype,version=vllm.__version__,
                host=platform.node(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))+'\n')
            f.flush()
    (D/(size+'.complete')).write_text('ok\n')
if __name__=='__main__':run(sys.argv[1])
