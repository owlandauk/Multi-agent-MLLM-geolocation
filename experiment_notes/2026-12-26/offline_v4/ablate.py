"""Hold the T0 routing decision fixed. Remove individual consensus components."""
from check_budget import inputs, masked
from supplement import paired
from replay import *


def main():
    data=json.load(gzip.open(sys.argv[1]))
    ext=json.load(gzip.open(sys.argv[2]))
    s=inputs('yfcc4k',data,ext)
    with gzip.open('budget_hits.csv.gz','rt') as f:
        rows=list(csv.DictReader(f))
    assert [r['row_hash'] for r in rows]==s.ids.tolist()
    use=np.array([int(r['extra_q5']) for r in rows],bool)
    a=np.where(use,s.med(C+[19]+Q),s.med(C+[19]))
    full=scale(s,a,x=False,fine=500,rule='city')
    assert summary(s,full)['net']==json.load(open('budget_checks.json'))['vs']['V3']['net']
    res={}
    for tag,anchor in [('Q5',s.med(C+Q)),('routed',a)]:
        ref=scale(s,anchor,x=False,fine=500,rule='city')
        for rule in ('city','all','off','redirect','dedup'):
            for fine in (200,500):
                p=scale(s,anchor,x=False,fine=fine,rule=rule)
                need=(~s.valid(anchor)&~s.valid(G))
                if rule!='off':
                    need |= s.valid(anchor)&s.valid(G)&(s.d(anchor,G)>1250-1e-6)
                m=masked(s,~need,N)
                assert np.array_equal(scale(m,anchor,x=False,fine=fine,rule=rule),p)
                r=paired(s,p,s.base)
                r.update(n_geo=int(need.sum()),vs_city=paired(s,p,ref))
                res[f'{tag}_{rule}_{fine}']=r
                print(tag,rule,fine,r['net'],round(r['macro'],4),r['n_geo'])
    Path('ablate.json').write_text(json.dumps({'n':s.n,'results':res},indent=2))


if __name__=='__main__':main()
