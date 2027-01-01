"""Prespecified tracks. One correction per proposal, recompute preferences at each round."""
from fusion import *
from sequential import sequence
from certify import certification

def cycles(s):
    out={}
    for q in ([[],Q] if s.hasQ else [[]]):
        for x in [False,True]:
            track=('mix' if q else 'same')+('_X' if x else '_7')
            cols=C+q
            groups=groups_for(q,x,True)
            f=lambda a:scale(s,a,x=x,rule='city',fine=500)
            start=f(medfast(s,cols))
            local=f(mbr(s,cols,'regional'))
            pool=global_vote(s,groups,'soft',shrink=False)
            pooled=f(best(s,pool,cols+([X] if x else [])))
            for mode in ('sl','yager'):
                prefix=track+'_'+mode
                p=combine(s,start,local,groups,mode)
                out[prefix+'_step1']=p
                p=combine(s,p,pooled,groups,mode)
                out[prefix+'_step2']=p
                # A non-geocoded fallback guards against errors introduced by a distant M.
                no_m=scale(s,medfast(s,cols),x=x,rule='off',fine=500)
                r=combine(s,p,no_m,groups,mode,aux=True)
                out[prefix+'_step3']=r
                # Thin evidence at fine radii: offer a local street refinement only once.
                ok=(s.d(r,V)<750)&s.street[:,V]
                backed=(s.supports(V,C,200)>=2)|(s.city[:,G]&(s.d(V,G)<200))
                if q:backed|=s.supports(V,q,200)>=2
                if x:backed|=s.d(V,X)<200
                out[prefix+'_step4']=np.where(ok&backed,V,r)
    return out

def references(s):
    # Explicit controls to isolate additional candidate sources.
    out={'single_no_M':s.original(x=False,cons=False),
         'single_no_M_fine':scale(s,x=False,rule='off',fine=500),
         '7B_sample5':medfast(s,C[1:])}
    for label,cols in ([('7B',C[1:]),('Q3',Q)] if s.hasQ else [('7B',C[1:])]):
        m=medfast(s,cols)
        score=s.U[:,:,cols].sum(2)
        b=best(s,score,cols)
        out[label+'_MBR5_tie']=np.where(score[s.i,b]>score[s.i,m]+1e-6,b,m)
    if s.hasQ:
        out.update(mixed_med=medfast(s,C+Q),lean5=scale(s,medfast(s,C+Q),x=False,rule='off',fine=500),
                   lean6=scale(s,medfast(s,C+[Q0]+Q),x=False,rule='off',fine=500))
    return out

if __name__=='__main__':
    s=init(Reader().split(DEV))
    out=cycles(s)
    r=recap(s,out)
    dump('round3_dev.json',r)
    show(r)
    p,c=sequence(s)
    d=recap(s,p)
    show(d)
    dump('sequential_dev.json',dict(results=d,costs=c))

