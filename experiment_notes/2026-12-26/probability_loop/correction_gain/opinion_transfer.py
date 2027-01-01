from allocation import *
from adaptive import AdaptivePlanner,Variant

def route_info(ds,b,opt):
    planner=AdaptivePlanner(opt)
    e=first_record(b)
    q,state=planner.initial(e)
    def score(paid):
        v=np.full(len(q),paid)
        return planner.verify_score(e,state,v,paid_response(b,v))
    return schedule_scores(ds,b,q,score(False),score(True))

def explore(ds):
    b=data(ds)
    base=route_info(ds,b,Variant())
    old=dict(options(ds,b))['floor_mix'][-1]
    assert all(np.array_equal(a,z) for a,z in zip(old,base[-1]))
    rows=[]
    for strength in ['fixed','raw','light','split','agreement','dispersion','duplicates','local','remote','vacant','conflict','corroborated']:
        for protect in (['off','street','tight','majority','supported','posterior','unconfirmed','isolated','all'] if strength=='fixed' else ['off','street']):
            c=Variant(strength=strength,protect=protect)
            r=route_info(ds,b,c)[-1]
            z=summary(ds,b,r)
            h=hits(b,*r)-b['ref']
            _,i=np.unique(b['group'],return_inverse=True)
            count=np.zeros((i.max()+1,5),int)
            np.add.at(count,i,h)
            # Approximate weakest standardized margin for triage only.
            zmin=(h.sum(0)/np.sqrt((count**2).sum(0))).min()
            rows.append(dict(ds=ds,prior=strength,guard=protect,pp=z['pp'],weak=round(zmin,3),
                           **{str(t):x for t,x in zip(T,z['net'])}))
    return rows

if __name__=='__main__':
    rows=[explore(ds) for ds in [DEV]+TEST]
    dump_csv('transfer.csv',sum(rows,[]))
    for a,z,q in zip(*rows):
        print(a['prior'],a['guard'],*[f"{b['pp']:.3f}/{b['weak']:.2f}" for b in (a,z,q)])
