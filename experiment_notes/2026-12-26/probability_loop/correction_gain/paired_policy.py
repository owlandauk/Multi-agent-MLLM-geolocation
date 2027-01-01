from names_eval import *
from sequential_gain import Sequential,SequentialPlanner

def names(ds,b):
    return dict(extra(ds,b),paid=b['refn'])

def info(ds,b,nm,opt):
    planner=SequentialPlanner(opt)
    e=first_record(b)
    q,state=planner.initial(e,nm)
    def score(paid):
        v=np.full(len(q),paid)
        return planner.verify_score(e,state,v,paid_response(b,v))
    return schedule_scores(ds,b,q,score(False),score(True))

def examine(ds):
    b=data(ds)
    nm=names(ds,b)
    cases={'first':Sequential(),'majority':Sequential(protect='majority'),
           'no_guard':Sequential(protect='off'),'street':Sequential(protect='street'),
           'valid':Sequential(source='valid'),'none':Sequential(source='none'),
           'all':Sequential(source='all'),'country':Sequential(source='country'),
           'lighter':Sequential(adjustment=.025),'stronger':Sequential(adjustment=.075),
           'discount':Sequential(adjustment=.07,independent=True),
           'raw':Sequential(sl=False),'noDST':Sequential(dst=False),
           'myopic':Sequential(lookahead=False),'forecast':Sequential(forecast=True),
           'remote':Sequential(strength='remote'),'split':Sequential(strength='split'),
           'dispersed':Sequential(strength='dispersion')}
    rows=[]
    for k,c in cases.items():
        r=info(ds,b,nm,c)[-1]
        z=summary(ds,b,r)
        rows.append(dict(ds=ds,policy=k,pp=z['pp'],**{str(t):x for t,x in zip(T,z['net'])}))
    return rows

if __name__=='__main__':
    rows=[examine(ds) for ds in [DEV]+TEST]
    dump_csv('paired_policy.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],*[','.join(str(r[str(t)]) for t in T) for r in group])
