"""Paired terminal ablations at identical action masks. No use of labels for selection at inference."""
from challenge import *
from dispatch import haversine
import json
def banks(ds,b,t,f):
    col=medoid_columns(ds,b)
    src={r['id']:r for r in archive().data[ds]['rows']}
    index=np.asarray(C)[b['anchor_col']]
    medhit=np.zeros_like(b['ref'])
    for i in np.flatnonzero(f['con']):
        r=src[b['ids'][i]]
        pt=xy(r['N'][N.index(col[i])])
        medhit[i]=haversine(*pt,*r['gt'])<=T
    assert np.array_equal(medhit[f['con']],b['ref'][f['con']])
    def choose(kind='balanced',veto=False,confirm=False,skip=True):
        z=corrected_bank(b,rule_masks(f)[kind])
        if skip:
            m=f['con']&~rule_masks(f)[kind]
            z['idx'][m,0]=col[m]
            z['hit'][m,0]=medhit[m]
        if confirm:
            m=f['con']&b['v_street']&(b['av']<=200)
            z['idx'][m,2]=V
            z['hit'][m,2]=b['v_hit'][m]
        if veto:
            for j in (2,3):
                m=(z['idx'][:,j]==V)&~b['v_city']&~b['v_street']
                z['idx'][m,j]=z['idx'][m,j-2]
                z['hit'][m,j]=z['hit'][m,j-2]
        return z
    out=dict(frozen=t,names=choose(),strict=choose('strict'),strong=choose('strong'),
          relative=choose('relative'),confirm=choose(confirm=True),
          coarse=choose(veto=True,skip=False),both=choose(veto=True),all=choose(veto=True,confirm=True),
          corroborate=choose('strict',True,True),relative_full=choose('relative',True,True))
    return out

def stats(ds,small):
    key,b,t,r,f=split(ds,small)
    result={}
    for tag,z in banks(ds,b,t,f).items():
        h=hits(z,*r[-1])
        diff=h-b['ref']
        _,group=np.unique(b['group'],return_inverse=True)
        a=np.zeros((group.max()+1,5),int)
        np.add.at(a,group,diff)
        from scipy.special import ndtr
        prob=ndtr(diff.sum(0)/np.sqrt((a**2).sum(0)))
        result[tag]=dict(net=diff.sum(0).tolist(),approx=float(prob.prod()),pp=round(pp(diff),4))
    return result
SPLITS=[(DEV,False),('yfcc4k',False),('yfcc26k',False),('yfcc26k',True)]
if __name__=='__main__':
    verify()
    rows=[stats(ds,m) for ds,m in SPLITS]
    for k in rows[0]:
        print(k,*[(r[k]['pp'],round(r[k]['approx'],3)) for r in rows],rows[-1][k]['net'])
    (DIR/'ablate_terminal.json').write_text(json.dumps(rows))
