from online37 import *
def verify(ds):
    src=cohort7(ds)
    dataset='yfcc26k' if ds not in DEV[:2] else ds
    base=ref.ROOT.parent/'geo_research_dec26'
    raw=json.load(gzip.open(base/'replay.json.gz'))[dataset]['rows']
    aux=json.load(gzip.open(base/'hypotheses.gz'))[dataset]['rows']
    index={r['tie']:r for r in raw}
    records=[]
    for tie in src.tie:
        r=index[tie]
        z=aux[r['id']]
        records.append(dict(B=r['B'],C=r['C'],G=r['G'],V=r['V'],N=r['N'],
            mass={country([None,None,c]):v for c,v in z[0].items() if country([None,None,c])},
            conf=[max(z[0].values(),default=0),max([p[1] for p in (z[1] or [])],default=0),
            max([p[1] for p in (z[2] or [])],default=0),*z[5:8]]))
    def masked(v,n):
        return [dict(r,V=r['V'] if v[i] else EMPTY,N=r['N'] if n[i] else [EMPTY]*5,mass=r['mass'] if v[i] else {},conf=r['conf'] if v[i] else [0]*6) for i,r in enumerate(records)]
    b,_=prepare(records,src.tie)
    b.vlim=src.vlim
    assert np.array_equal(b.co[:,:,None]==b.co[:,None],src.co[:,:,None]==src.co[:,None])
    for key in ['D','a','spec','text','H','init','paid']:
        assert np.array_equal(getattr(b,key),getattr(src,key)),(key,np.sum(getattr(b,key)!=getattr(src,key)))
    with np.load(F37/ds/'arms.npz') as z:
        assert np.allclose(c11_priority(records,b),z['qC11'])
        c,rows=prepare(masked(src.v,b.paid),src.tie)
        assert np.array_equal(decide(visible(c,src.v,b.paid)),z['tC11'][2*src.v+b.paid,b.i])
        off=np.zeros_like(b.i,bool)
        first=first_wave(b)
        x,rows=prepare(masked(first,off),src.tie)
        scores=priority(x,rows)
        for tag,key in [('full','111'),('myopic','110'),('simple','simple')]:
            if ds not in DEV[:2]:assert np.allclose(scores[tag],z['q'+key]),(tag,np.max(abs(scores[tag]-z['q'+key])))
            v=select_v(b,z['q'+key])
            x,rows=prepare(masked(v,off),src.tie)
            n=select_n(x,v)
            m=routes(b,z['q'+key],z['n'+key])
            assert np.array_equal(m,2*v+n)
            x,rows=prepare(masked(v,n),src.tie)
            lex=access37(ds,x,visible(x,off,off)).places
            t,inputs=terminal(x,rows,lex)
            delta=t[m,b.i]!=z['t'+key][m,b.i]
            print(ds,key,len(b.i),'different',delta.sum(),flush=True)
            assert not delta.any()
if __name__=='__main__':verify('disjoint')
