from experiment_ecg import *
from resolution import ResolutionPlanner,Config

def simulate(ds,b,opt,geo,all_scores=False):
    return route(ds,b,opt,geo,all_scores,ResolutionPlanner)

def assess(ds,b,geo,configs):
    rows=[]
    for name,c in configs.items():
        r=simulate(ds,b,c,geo)
        s=summary(ds,b,r)
        rows.append(dict(ds=ds,policy=name,pp=s['pp'],**{str(t):x for t,x in zip(T,s['net'])}))
    return rows

def candidates():
    opts={}
    for floor,mix,u in product((5.,25.,100.),(0.,.5),(.0,.015)):
        opts[f'{floor}_{mix}_{u}']=Config(floor=floor,mix=mix,ignorance=u)
    opts.update(geo=Config(graph=True),default=Config(),strong=Config(harm=2.),
                weak=Config(strength=.5),no_echo=Config(mix=0.),moderate=Config(harm=.5),
                seek=Config(graph=True,routing=.01),avoid=Config(graph=True,routing=-.01))
    return opts

def dump_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    out=[]
    for ds in [DEV]+TEST:
        b=data(ds)
        out+=assess(ds,b,graph_data(ds,b),candidates())
    dump_csv('sensitivity.csv',out)
    for k in candidates():
        print(k,*[(r['pp'],min(r[str(t)] for t in T)) for r in out if r['policy']==k])
