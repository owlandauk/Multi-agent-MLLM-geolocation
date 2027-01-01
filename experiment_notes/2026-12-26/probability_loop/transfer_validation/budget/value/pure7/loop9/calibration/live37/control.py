"""One causal pass. Seal V37 before purchasing any extra control observations."""
from online37 import *
import os,time,re,hashlib
from pathlib import Path
from collections import Counter
import json
OUT=Path('stream')
os.umask(0o077)

def read(path):return json.loads(Path(path).read_text())
def put(path,obj):
    buf=json.dumps(obj,allow_nan=False,sort_keys=True)
    if path.exists():
        assert path.read_text()==buf,path
        return
    tmp=path.with_suffix('.tmp')
    tmp.write_text(buf)
    tmp.replace(path)
def checksum(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def gazetteer():
    import geonamescache,pycountry
    assert geonamescache.__version__=='3.0.0'
    gc=geonamescache.GeonamesCache(min_city_population=1000)
    cities=list(gc.get_cities().values())
    coords=np.array([[r['latitude'],r['longitude']] for r in cities])
    country_codes={country([None,None,x]):r.alpha_2 for r in pycountry.countries for x in [r.name,getattr(r,'common_name',r.name),getattr(r,'official_name',r.name)]}
    country_codes.update({country([None,None,item['name']]):key for key,item in gc.get_countries().items()})
    index=defaultdict(list)
    for j,c in enumerate(cities):
        for text in {place(w) for w in [c['name'],*c['alternatenames']] if w and w.isascii()}:
            if text:index[text,c['countrycode']].append(j)
    @lru_cache(maxsize=None)
    def lookup(w,cc):
        items=index.get((w,cc))
        if not items:return -1
        ranked=sorted(items,key=lambda j:-cities[j]['population'])
        top=ranked[0]
        if len(ranked)==1:return top
        strongest=cities[top]['population']
        if strongest>=5*cities[ranked[1]]['population']:return top
        if np.max(geo(coords[top],coords[ranked]))<100:return top
        return -1
    def point(city,c):
        j=lookup(city,country_codes.get(c,''))
        return coords[j].tolist() if j>=0 else None
    return point

def parse(raw):
    if isinstance(raw,dict):return raw
    for m in re.finditer(r'\{',raw):
        try:return json.JSONDecoder().raw_decode(raw[m.start():])[0]
        except ValueError:pass
    return {}

def field(x,key):
    v=x.get(key)
    return v.strip() if isinstance(v,str) else ''

def direct(raw):
    x=parse(raw)
    try:
        lat,lon=float(x['latitude']),float(x['longitude'])
        if not (abs(lat)<=90 and abs(lon)<=180):raise ValueError
    except (ValueError,TypeError,KeyError):lat=lon=None
    return (lat,lon,field(x,'country'),field(x,'city'),None)

def geocoder(point):
    from country_aliases import continent_of,canonicalize_country
    cache={}
    hashes={}
    for path in [Path('../yfcc26k_img3k_best_gates_20261203/frozen_geocode_cache.json'),
                 Path('../yfcc4k_nominatim_remap_20261214/geocode_cache.json')]:
        hashes[path.name]=checksum(path)
        for k,pos in read(path).items():
            if pos:cache[k.strip().casefold()]=pos
    centroids={'Africa':(1.65,17.83),'Asia':(34.05,100.62),'Europe':(54.53,15.26),
               'North America':(54.53,-105.26),'South America':(-8.78,-55.49),
               'Oceania':(-22.74,140.02),'Antarctica':(-82.86,21.)}
    def locate(raw):
        x=parse(raw)
        c=country([None,None,field(x,'country')])
        city=field(x,'city')
        def item(pos,level):return (*pos,c,city,level)
        for key in ('street','city'):
            name=field(x,key)
            if not name or name.lower() in ('unknown','none','n/a','null'):continue
            embedded=canonicalize_country(name)
            if c and embedded and embedded!=c:continue
            if c and c not in name.lower():
                pos=cache.get((name+', '+c).casefold())
                if not pos and key=='city':pos=point(place(name),c)
                if pos:return item(pos,key+'_country_qualified')
            pos=cache.get(name.casefold())
            if pos:return item(pos,key+'_bare')
        pos=cache.get(c.casefold())
        if pos:return item(pos,'country')
        vote=Counter()
        for k,v in sorted((x.get('country_posterior') or {c:1.}).items(),key=lambda z:-z[1])[:3]:
            cont=continent_of(k)
            if cont in centroids:vote[cont]+=v
        return item(centroids[vote.most_common(1)[0][0]],'continent_fallback') if vote else item([None,None],None)
    return locate,hashes

def live():
    ids=read('osv_ready.json')
    assert len(set(ids))==len(ids)==256
    tie=np.asarray([hashlib.sha256(i.encode()).hexdigest()[:16] for i in ids])
    assert len(set(tie))==len(ids)
    off=np.zeros(len(ids),bool)
    allrows=~off
    answers={k:{} for k in 'BCGVN'}
    phases={}
    def collect(tag,key,mask):
        items=np.flatnonzero(mask).tolist()
        if tag not in 'BCG':put(OUT/(tag+'.request'),items)
        path=OUT/(tag+'.done')
        print('await',tag,len(items),time.ctime(),flush=True)
        while not path.exists():time.sleep(8)
        meta=read(path)
        log=OUT/(tag+'.jsonl')
        assert meta==dict(task=key,n=len(items),sha=checksum(log))
        seen=[]
        for line in log.read_text().splitlines():
            r=json.loads(line)
            for i,raw in zip(r['indices'],r['answers'],strict=True):
                assert i not in answers[key]
                seen.append(i)
                if key=='B':val=direct(raw)
                if key=='C':val=list(map(direct,raw))
                if key=='G':val=locate(raw)
                if key=='V':
                    h=raw.get('country_posterior') or {}
                    val=(locate(raw),{country([None,None,c]):v for c,v in h.items() if country([None,None,c])},
                         [max(h.values(),default=0),0,0,0,0,0])
                if key=='N':val=list(map(locate,raw))
                answers[key][i]=val
        assert seen==items
        phases[tag]=meta
    def state(v,n):
        rows=[]
        for i in range(len(ids)):
            p,h,c=answers['V'][i] if v[i] else (EMPTY,{},[0]*6)
            rows.append(dict(B=answers['B'][i],C=answers['C'][i],G=answers['G'][i],
                V=p,mass=h,conf=c,N=answers['N'][i] if n[i] else [EMPTY]*5))
        b,records=prepare(rows,tie)
        return b,records,rows
    def predict(v,n,mode='v37'):
        b,r,_=state(v,n)
        if mode=='c11':
            k=decide(visible(b,v,n))
            pool=b.P
        else:
            t,inputs=terminal(b,r,lex)
            k=t[2*v+n,b.i]
            pool=points37(b,inputs,lex)
        assert not np.any((k==8)|((k==7)&~v)|((k>=9)&(k<14)&~n))
        return seal(pool[b.i,k],v,n,k)
    def seal(pos,v,n,k):
        return dict(pos=[p.tolist() if np.isfinite(p).all() else None for p in pos],
                    v=np.flatnonzero(v).tolist(),n=np.flatnonzero(n).tolist(),k=k.tolist())
    cold=time.perf_counter()
    point=gazetteer()
    locate,hashes=geocoder(point)
    print('geocoder init',time.perf_counter()-cold,hashes,flush=True)
    for task in 'BCG':collect(task,task,allrows)
    b,r,_=state(off,off)
    names,_=lookups(b,r)
    lex=np.full_like(b.P,np.nan)
    for i in b.i:
        for j in range(7):
            p=r[i][j]
            z=point(names[i,j],country(p)) if xy(p) else None
            if z:lex[i,j]=z
    print('input availability',np.isfinite(b.P[:,:7,0]).sum(0),'quota',b.vlim,b.nlim,flush=True)
    pilot=first_wave(b)
    collect('pilot','V',pilot)
    x,rows,_=state(pilot,off)
    scores=priority(x,rows)
    masks={key:select_v(b,q) for key,q in scores.items()}
    v=masks['full']
    collect('planV','V',v&~pilot)
    n=select_n(state(v,off)[0],v)
    collect('planN','N',n)
    result={'full':predict(v,n)}
    put(OUT/'sealed.json',dict(ids=ids,full=result['full'],phases=phases,version=Path('VERSION').read_text(),geocoder=hashes))
    print('V37 sealed',checksum(OUT/'sealed.json'),time.ctime(),flush=True)
    # Complete V only for counterfactual controls. C11 buys N before choosing V.
    collect('controlV','V',~v)
    extra={tag:select_n(state(m,off)[0],m) for tag,m in masks.items() if tag!='full'}
    needed=b.paid.copy()
    for nm in extra.values():needed|=nm
    collect('controlN','N',needed&~n)
    c,_,rows=state(off,b.paid)
    cv=take(c11_priority(rows,c),allrows,b.tie,b.vlim)
    result['c11']=predict(cv,b.paid,'c11')
    result['c11alloc']=predict(cv,b.paid)
    result['plan_c11']=predict(v,n,'c11')
    for key,nm in extra.items():result[key]=predict(masks[key],nm)
    for a in result.values():assert (len(a['v']),len(a['n']))==(b.vlim,b.nlim)
    result['beforeN']=predict(v,off)
    result['beforeV']=predict(off,off)
    result['bare']=seal(b.P[:,0],off,off,b.i*0)
    k=five_medoid(b)
    result['five']=seal(b.P[b.i,k],off,off,k)
    put(OUT/'predictions.json',dict(ids=ids,arms=result,phases=phases))
    print('controls sealed',checksum(OUT/'predictions.json'),time.ctime(),flush=True)
if __name__=='__main__':live()
