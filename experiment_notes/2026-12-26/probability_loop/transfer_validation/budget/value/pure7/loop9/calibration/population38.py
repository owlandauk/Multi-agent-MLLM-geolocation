"""Descriptive geographic metadata from a static, local GeoNames index."""
from trials38 import *
from scipy.spatial import cKDTree
from sphere import embed
WORLD=DATA/'population38.npz'
def build():
    import geonamescache
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    iso=np.array([r['countrycode'] for r in cities])
    pop=np.array([r['population'] for r in cities],float)
    countries=gc.get_countries()
    capital=np.array([countries.get(r['countrycode'],{}).get('capital')==r['name'] for r in cities])
    maxpop={cc:pop[iso==cc].max() for cc in np.unique(iso)}
    ratios=pop/np.maximum(np.array([maxpop[c] for c in iso]),1.)
    np.savez_compressed(WORLD,coords=coords,pop=pop,ratios=ratios,capital=capital)
@lru_cache(maxsize=1)
def world():
    with np.load(WORLD) as z:
        return cKDTree(embed(z['coords'])),z['pop'],z['ratios'],z['capital']
def meta38(b,s,g):
    tree,pop,ratio,capital=world()
    coords=np.where(s.ok[:,:,None],b.P,np.nan)
    shift=geo(coords,g)
    coords=np.where((shift<750)[:,:,None],g,coords)
    d,idx=tree.query(embed(np.nan_to_num(coords)),k=8)
    d*=6371
    best=idx[:,:,0]
    local=pop[idx]*np.exp(-.5*(d/25)**2)
    peak=local.max(2)
    bg=np.log10(1+peak)
    return dict(cap=capital[best]*1.,share=ratio[best],size=(bg-5)/2,
                central=(bg>=6)*1.,low=(bg<=4)*1.,dist=d[:,:,0]/(5+d[:,:,0]),
                edge=np.log1p(pop[best])/15.,native=(shift<=25)*1.,
                large=(pop[best]>=1e6)*1.)
def rerank(b,s,k,w,inputs,g,old,lookup):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    finish,m,f,mat,z,oldx=terms(s)
    out={}
    for tag,v in meta38(b,s,g).items():
        v=v*valid
        for sign in (-.5,.5):
            adj=(mat*np.expm1(sign*v[:,None])).sum(2)
            j=finish(f+adj,m+.5*adj)
            gap=D[i,k,j]
            ok=(j!=k)&(gap>200)&(D[i,j,oldx]>200)
            for label,gate in [('near',gap<=2500),('far',gap>2500),('direct',k<6),('g',k==6),('v',~s.spec[:,7])]:
                out[tag,sign,label]=np.where(ok&gate,j,old)
    return out
if __name__=='__main__':
    if 'build' in sys.argv:build()
    y=assess38(rerank)
    rank37(y)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2,4],z[1][3:,4].sum()))[:5]:
        print(k,v[:2].sum(1),v[2],v[3:].sum(0))
