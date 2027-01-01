"""Deployment-visible text and confidence from already purchased 7B calls."""
from confirm7 import *
from evidence7 import popularity
from scipy.spatial import cKDTree

def features7():
    parent=ref.ROOT.parent/'geo_research_dec26'
    aux=json.load(gzip.open(parent/'hypotheses.gz'))
    data=json.load(gzip.open(parent/'replay.json.gz'))
    for ds in ALL[:3]:
        tag=ds if ds!='complete' else 'yfcc26k'
        b=read(ds)
        rows={r['tie']:r for r in data[tag]['rows']}
        signals=[]; conf=[]
        for tie in b.tie:
            r=rows[tie];z=aux[tag]['rows'][r['id']]
            pts=[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']]
            def detail(t):
                city=(t[3] or '').lower().strip()
                return bool(city and city!=(t[2] or '').lower() and city!=country(t) and
                 not any(a in city for a in ('unknown','not ','unspec','unclear','unident','n/a','undetermin','unavailable','cannot')))
            signals.append([detail(t) for t in pts])
            conf.append([max(z[0].values(),default=0),max([p[1] for p in (z[1] or [])],default=0),
                         max([p[1] for p in (z[2] or [])],default=0),*z[5:8]])
        np.savez_compressed(ROOT/(ds+'_signal.npz'),tie=b.tie,text=signals,conf=np.nan_to_num(np.array(conf,float)))

def enrich(b,name):
    ds=name if name in ALL[:2] else 'complete'
    with np.load(ROOT/(ds+'_signal.npz')) as x:
        j=np.argsort(x['tie'])[np.searchsorted(np.sort(x['tie']),b.tie)]
        assert np.array_equal(b.tie,x['tie'][j])
        b.text=x['text'][j]; b.conf=x['conf'][j]
    return b

def visible(b,v=None,n=None):
    s=view(b,v,n)
    s.text=b.text&s.ok
    s.conf=b.conf*s.v[:,None]
    return s

if __name__=='__main__':features7()
