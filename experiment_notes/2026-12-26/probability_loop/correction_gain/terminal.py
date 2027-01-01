"""Paired terminal cross-checks. Only use records acquired by the chosen path."""
from refine import *
BASELINE=Config(floor=25.,mix=0.,ignorance=.015)
def overrides(s,b,v,x,base):
    # Forbid unavailable responses before constructing any relation.
    assert np.array_equal(s.ids,b['ids'])
    m=hidden(s,{V:~v,X:~x,**{j:~b['refn'] for j in N}})
    def same(i,j):
        return (m.cc[m.i,i]==m.cc[m.i,j])&(m.cc[m.i,i]!='')&m.valid(i)&m.valid(j)
    d=m.d
    out={}
    a=m.A
    for rad in (25,100,200):
        for i,j,tag in [(V,G,'vg'),(V,X,'vx'),(G,X,'gx')]:
            close=(d(i,j)<=rad)&(d(base,i)>200)
            if i==V:close &= m.street[:,V]|m.city[:,V]
            if G in (i,j):close &= m.city[:,G]
            for name,mask in [('dist',close),('country',close&same(i,j))]:
                out[f'{tag}_{rad}_{name}']=np.where(mask,i,base)
    # Country corroboration in the V, G and X families, independent of coordinates.
    for i,j,k,tag in [(V,G,X,'v'),(G,V,X,'g'),(X,V,G,'x')]:
        endorse=(same(i,j).astype(int)+same(i,k).astype(int))
        precise=(m.street[:,i]|m.city[:,i]) if i!=X else m.valid(i)
        disagree=precise&~same(i,base)&(d(i,base)>200)
        for need in [1,2]:
            out[f'country_{tag}_{need}']=np.where(disagree&(endorse>=need),i,base)
    # When a hierarchy response is a centroid, prefer the existing no-V result.
    alt=b['idx'][m.i,x.astype(int)]
    coarse=(base==V)&v&~m.street[:,V]&~m.city[:,V]
    out['coarse_veto']=np.where(coarse,alt,base)
    out['nostreet_veto']=np.where(v&(base==V)&~m.street[:,V],alt,base)
    return out

if __name__=='__main__':
    rows=[]
    for ds in [DEV]+TEST:
        b=data(ds)
        s=archive().split(ds)
        v,x,el=simulate(ds,b,BASELINE,None)
        base=b['idx'][s.i,2*v+x]
        assert np.array_equal(hits(b,v,x),s.hit(base))
        for key,z in overrides(s,b,v,x,base).items():
            diff=s.hit(z).astype(int)-s.hit(base)
            rows.append(dict(ds=ds,policy=key,changed=int((base!=z).sum()),pp=round(pp(diff),4),
                             **{str(t):int(hit) for t,hit in zip(T,diff.sum(0))}))
    dump_csv('terminal.csv',rows)
    for k in dict.fromkeys(r['policy'] for r in rows):
        print(k,[r['pp'] for r in rows if r['policy']==k])
