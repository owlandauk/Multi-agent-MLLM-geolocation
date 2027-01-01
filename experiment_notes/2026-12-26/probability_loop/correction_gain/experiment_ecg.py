"""One output coordinate per image. Keep the four-branch outcome bank outside the agents."""
from source import *
from agents import PlannerAgent,Options,membership
from dataclasses import replace,asdict
from functools import lru_cache

@lru_cache(maxsize=1)
def archive():
    return Reader()

def graph_data(ds,b):
    rows=archive().data[ds]['rows']
    assert [r['id'] for r in rows]==b['ids'].tolist()
    direct=np.array([[country(z) for z in [a['B'],*a['C']]] for a in rows])
    return membership(direct,np.array([country(a['G']) for a in rows]))

def route(ds,b,opt,geo=None,all_scores=False,engine=PlannerAgent):
    a=engine(opt)
    e=first_record(b)
    score,belief=a.start(e,geo)
    nv,nx=QUOTAS[ds]
    v=take(score,np.ones(len(score),bool),e.tie,nv)
    eligible=np.where(v,b['eligible'][:,1],b['eligible'][:,0])
    def priority(m):
        return a.review(e,belief,m,paid_response(b,m))
    x=take(priority(v),eligible,e.tie,nx)
    r=(v,x,eligible)
    if all_scores:return score,priority(np.zeros_like(v)),priority(np.ones_like(v)),r
    return r

def summary(ds,b,r):
    h=hits(b,*r).astype(int)
    d=h-b['ref']
    return dict(net=d.sum(0).tolist(),pp=round(pp(d),5),
                fixed=(d>0).sum(0).tolist(),broken=(d<0).sum(0).tolist())

def save(name,out):
    (HERE/name).write_text(json.dumps(out,indent=1,allow_nan=False))

def develop():
    b=data(DEV)
    out=[]
    # Only use Im2GPS3K to choose the default. Keep other settings for sensitivity.
    for strength,mix,harm,u in product((.5,2.),(0.,.5,.75),(1.,2.),(0.,.025)):
        opt=Options(strength=strength,mix=mix,harm=harm,ignorance=u)
        r=route(DEV,b,opt)
        s=summary(DEV,b,r)
        out.append((opt,s))
    opt,s=max(out,key=lambda item:(min(item[1]['net']),item[1]['pp']))
    print(opt,s)
    target=HERE/'choice.json'
    choice=dict(options=asdict(opt),development=s,sha=sha(HERE/'agents.py'))
    if target.exists():assert choice==json.loads(target.read_text())
    else:save('choice.json',choice)

def selected():
    a=json.loads((HERE/'choice.json').read_text())
    assert a['sha']==sha(HERE/'agents.py')
    return Options(**a['options'])

def analyze(ds):
    b=data(ds)
    geo=graph_data(ds,b)
    opt=selected()
    variants=dict(ecg=opt,graph=replace(opt,graph=True),no_city=replace(opt,protect=False),
        no_update=replace(opt,update=False),myopic=replace(opt,lookahead=False),
        no_harm=replace(opt,harm=0.),no_bonus=replace(opt,ignorance=0.),
        no_echo=replace(opt,mix=0.),echo=replace(opt,mix=.75))
    factorial={}
    for sl,dst,plan in product((0,1),repeat=3):
        switches=(sl,dst,plan)
        variants[''.join(map(str,switches))]=replace(opt,sl=sl,dst=dst,plan=plan)
    routes={k:route(ds,b,c,geo) for k,c in variants.items()}
    for name,pair in PAIRS.items():routes[name]=staged(b,QUOTAS[ds],*pair)
    result={}
    full=hits(b,*routes['ecg'])
    for k,r in routes.items():
        assert (r[0].sum(),r[1].sum())==QUOTAS[ds]
        assert not np.any(r[1]&~r[2])
        z=summary(ds,b,r)
        if k.isdigit():factorial[tuple(map(int,k))]=hits(b,*r).astype(int)
        d=paired(full-hits(b,*r),b['group'])
        z.update(effect=d['macro'],ci=d['macro95'])
        result[k]=z
        if k in ('ecg','graph','no_city','no_harm','no_bonus','hybrid','011','101','110'):
            print(ds,k,z['net'],z['pp'],flush=True)
    return dict(results=result,contrasts=contrasts(ds,b,factorial))

if __name__=='__main__':
    develop()
    save('effects.json',{ds:analyze(ds) for ds in [DEV]+TEST})
