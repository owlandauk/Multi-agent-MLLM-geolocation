from inspect13 import *
from gaz import geo,place
from collections import defaultdict, Counter

def build():
    source=json.load(gzip.open(ref.ROOT.parent/'geo_research_dec26'/'replay.json.gz'))
    for ds in (*DEV,*ALL[2:]):
        tag=ds if ds in DEV[:2] else 'yfcc26k'
        b=cohort7(ds)
        bytie={row['tie']:row for row in source[tag]['rows']}
        rows=[bytie[t] for t in b.tie]
        gaz=defaultdict(Counter)
        pairs=defaultdict(Counter)
        for r in rows:
            g=r['G']
            p=place(g[3]);c=country(g)
            if p and c and g[4] in CITY_LEVEL and xy(g):
                gaz[p,c][xy(g)]+=1
            for sample in [r['B'],*r['C']]:
                p=place(sample[3]);c=country(sample)
                if p and c and xy(sample):pairs[p,c][xy(sample)]+=1
        def locate(o,ref,demand):
            p=place(o[3]);c=country(o)
            item=ref[p,c]
            if not item:return (np.nan,np.nan)
            best=item.most_common(1)[0][0]
            cnt=sum(n for pos,n in item.items() if haversine(*best,*pos)<100)
            return best if cnt>=max(demand,.8*sum(item.values())) else (np.nan,np.nan)
        def resolve(r,ref,n):
            return [locate(o,ref,n) for o in [r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']]]
        np.savez_compressed(DATA/(ds+'_geo15.npz'),tie=b.tie,geo=np.array([resolve(r,gaz,1) for r in rows]),
                        text=np.array([resolve(r,pairs,5) for r in rows]))
        print(ds,len(gaz),flush=True)
def cached(ds,b,s):
    with np.load(DATA/(ds+'_geo15.npz')) as x:
        assert np.array_equal(b.tie,x['tie'])
        return np.where(s.ok[:,:,None],x['geo'],np.nan),np.where(s.ok[:,:,None],x['text'],np.nan)
def summary(ds):
    b,s,k,t=current(ds)
    for sub in cached(ds,b,s):
        d=geo(sub,b.P)
        approx=geo(sub,b.gt[:,None])[:,:,None]<=RADII
        m=(d>200)&s.ok
        print(ds,m.sum(0)[:8],(approx-b.hit)[m].sum(0))
if __name__=='__main__':
    build()
    for ds in DEV:summary(ds)
