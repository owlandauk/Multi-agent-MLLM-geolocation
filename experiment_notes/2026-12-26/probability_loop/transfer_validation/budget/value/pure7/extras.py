"""Non-parametric country mass from the hierarchy, available only after V."""
from archive import *
import functools

def build():
    t=ref.ROOT.parent/'geo_research_dec26'
    aux=json.load(gzip.open(t/'hypotheses.gz'))
    data=json.load(gzip.open(t/'replay.json.gz'))
    for name in ['im2gps3k','yfcc4k','complete']:
        tag=name if name!='complete' else 'yfcc26k'
        b=read(name)
        src={row['tie']:row for row in data[tag]['rows']}
        P=[];H=[]
        for tie in b.tie:
            r=src[tie]
            z=aux[tag]['rows'][r['id']]
            assert z[8]=='llm' and not z[9]
            prob={country([None,None,c]):v for c,v in z[0].items() if country([None,None,c])}
            t0=[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']]
            H.append([prob.get(country(p),0.) for p in t0])
            P.append([xy(p) or [np.nan,np.nan] for p in t0])
        coords=np.array(P,float)
        gt=np.array([src[t]['gt'] for t in b.tie])
        np.savez(ROOT/(name+'_geo.npz'),tie=b.tie,P=coords,H=np.array(H),gt=gt)

@functools.lru_cache(maxsize=3)
def full(name):
    with np.load(ROOT/(name+'_geo.npz')) as z:return SimpleNamespace(**z)
def extra(b,name):
    z=full(name if name in ALL[:2] else 'complete')
    j=np.argsort(z.tie)[np.searchsorted(np.sort(z.tie),b.tie)]
    assert np.array_equal(b.tie,z.tie[j])
    b.P=z.P[j];b.H=z.H[j];b.gt=z.gt[j]
    return b
if __name__=='__main__':build()
