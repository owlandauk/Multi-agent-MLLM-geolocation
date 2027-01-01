"""Paired finite horizon comparisons with common terminal decisions."""
from resolve import *
from dataclasses import dataclass

def components(ds,b,nm):
    return {k:info(ds,b,nm,replace(LOOKAHEAD,sl=k[0],dst=k[1],lookahead=k[2]))
            for k in product((0,1),repeat=3)}

def propose(ds,b,f,cs,bits,prior='mixed',future='old',terminal='balanced'):
    sl,dst,plan=bits
    q,x0,x1,_=cs[bits]
    a,m=f['av'],f['mv']
    con=f['con']
    city=b['city']
    trigger=rules(f)[terminal]
    gap=con&~trigger&f['city']
    # Unreachable X branches have zero continuation value. A forced city
    # prediction can never be changed by V even at perfect local agreement.
    def score(p):
        regular=cs[sl,dst,p][0]
        raw=cs[0,dst,p][0]
        if prior=='mixed':return regular
        if prior=='late':return raw
        if prior=='city':return np.where(city,regular,raw)
        if prior=='unresolved':return np.where(con,raw,regular)
        if prior=='named':return np.where(b['refn'],regular,raw)
        if prior=='weak':return np.where(((b['dist']<=750).sum(1)<4)&city,regular,raw)
        if prior=='average':return (regular+raw)*.5
        raise KeyError(prior)
    now=score(0)
    q=score(plan)
    if future!='old':
        use=~con
        if future=='city':use=use&city
        if future=='open':use=use&~city
        if future=='remote':use=use&city&(b['geo']>1000)
        if future=='near':use=use&city&(b['geo']<=1000)
        if future=='uncertain':use=use&((b['dist']<=750).sum(1)<4)
        if future=='closable':use=use&~(city&(b['geo']>1000))
        q=np.where(use,q,now)
    if future=='prune':q=np.where(gap,-1.,q)
    return schedule_scores(ds,b,q,x0,x1)

def scan(ds):
    b=data(ds)
    f=evidence_bank(ds)
    nm=names(ds,b)
    cs=components(ds,b,nm)
    t=corrected_bank(b,rules(f)['balanced'])
    rows=[]
    for prior in ('mixed','late','average','city','weak','named','unresolved'):
        for future in ('old','feasible','prune','city','open','remote','near','uncertain','closable'):
            if prior!='mixed' and future not in ('old','feasible','prune','closable','near'):continue
            bank={k:hits(t,*propose(ds,b,f,cs,k,prior,future)[3]).astype(int) for k in cs}
            net=(bank[1,1,1]-b['ref']).sum(0)
            item=dict(ds=ds,prior=prior,future=future,pp=pp(bank[1,1,1]-b['ref']))
            for i,k in enumerate(['SL','DST','plan']):
                effect=[int((bank[bits]-bank[bits[:i]+(0,)+bits[i+1:]]).sum()) for bits in bank if bits[i]]
                item[k]=sum(effect)/4
                item[k+'_full']=effect[-1]
            item.update({str(t):int(k) for t,k in zip(T,net)})
            rows.append(item)
    return rows

if __name__=='__main__':
    rows=[scan(ds) for ds in [DEV]+TEST]
    dump_csv('branches.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['prior'],group[0]['future'],*[(r['SL'],r['plan']) for r in group])
