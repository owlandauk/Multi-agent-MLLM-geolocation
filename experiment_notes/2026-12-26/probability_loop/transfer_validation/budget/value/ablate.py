"""Separate Bellman continuation from placement of the final point."""
from dv_replay import *
from belief import backup
from dv_decision import priority

def run(b):
    h=Horizon(b.D[:,:7,:7],b.city)
    initial=backup(h.prior,h.U,h.X)[0]
    price=np.partition(initial,-b.limit)[-b.limit]
    value,_=h.plan(price)
    myopic=backup(h.prior,h.U,h.V)[0]
    pair=ref.planners(b)
    scores=[]
    for j in (0,1):
        f=feat(b,np.full(len(b.i),j,bool))
        scores.append(priority(*f[:5],pair[1]['plan'][:,j]))
    hybrid=np.column_stack(scores)
    result={}
    for key,q in [('frozen',b.vscore),('finite',value),('myopic',myopic),
                  ('continuation',b.vscore+value-myopic)]:
        v=pick(b,q,np.ones(len(b.i),bool),b.vquota)
        dv=np.where(v[:,None],b.D[:,7,:7],1e6)
        post=h.decide(dv,v)[0]
        for tag,r in [('feedback',np.repeat(post[:,None],2,axis=1)),('static',np.repeat(initial[:,None],2,axis=1)),
                      ('hybrid',hybrid),('flat',pair[1]['neutral']),('plan',pair[1]['plan'])]:
            sel=ref.schedule(b,q,r)
            assert np.array_equal(v,sel>=2)
            result[key+'_'+tag]=(b.out[sel,b.i]-b.med).mean(0)*100
    return result

if __name__=='__main__':
    for name in sys.argv[1:]:
        data=[run(setup(name,c)) for c in COMB]
        out={k:np.stack([t[k] for t in data]) for k in data[0]}
        np.savez(CACHE/name/'decision_arms.npz',**out)
        print(name,'backups, feedback, frozen+continuation vs hybrid',np.round([
            (out['finite_feedback']-out['myopic_feedback']).mean(),
            (out['finite_feedback']-out['finite_static']).mean(),
            (out['continuation_hybrid']-out['frozen_hybrid']).mean()],5),flush=True)
