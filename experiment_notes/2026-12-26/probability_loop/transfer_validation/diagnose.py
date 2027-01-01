from freeze import verify
from check_regional import *
from pathlib import Path
DIR=Path(__file__).resolve().parent
def split(ds,subset=False):
    b=data(ds)
    t,_,ps,_=regional_plans(ds,b)
    keep=b['mask_no_dev_or_4k_author'] if subset else np.ones(len(b['ids']),bool)
    key=ds+'_authors' if subset else ds
    QUOTAS[key]=tuple(round(mask*keep.mean()) for mask in QUOTAS[ds])
    def sub(bank):return {k:val[keep] for k,val in bank.items()}
    new,raw=sub(t),sub(b)
    scores=[q[keep] for q in ps['main'][:3]]
    routes=schedule_scores(key,new,*scores)
    f=sub(evidence_bank(ds))
    assert np.array_equal(new['hit'],corrected_bank(raw,rules(f)['balanced'])['hit'])
    return key,raw,new,routes,f
if __name__=='__main__':
    verify()
    ds,b,t,r,f=split('yfcc26k',True)
    h=hits(t,*r[-1]);d=h-b['ref']
    v,x,el=r[-1]
    j=t['idx'][np.arange(len(v)),2*v+x]
    print('net',d.sum(0),'fix',(d>0).sum(0),'loss',(d<0).sum(0))
    for k,m in [('con',f['con']),('keep',rules(f)['balanced']),('tight',f['con']&(f['av']==f['mv'])),('skip V',~v),('skip X',el&~x),('V',j==V),('X',j==X),('G',j==G),('A',np.isin(j,C)),('N',np.isin(j,N)),('street',v&b['v_street']),('country',v&~b['v_city']&~b['v_street'])]:
        print(k,m.sum(),d[m].sum(0), (d[m]<0).sum(0)[[0,-1]])
    for tag,a in rules(f).items():
        z=hits(corrected_bank(b,a),*r[-1])-b['ref']
        print(tag,z.sum(0))

