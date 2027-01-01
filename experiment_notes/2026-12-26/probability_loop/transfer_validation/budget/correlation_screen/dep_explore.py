from dep_route import *
def rankers(b,j):
    f=feat(b,j)
    z,obs=changes(*f)
    q=obs['q']
    scores=channels(*f)
    out={k:scores[k] for k in ('gain_inactive','neutral','consensus','agreement','moves','pivot')}
    tight=obs['tight']
    common=obs['common']
    far=obs['ag']>200
    both=obs['s7']*obs['s3']/9.
    for name in z:
        out[name]=q+z[name]
    for name in ['net','mixed','correlated','credible','risk','pos']:
        out['mix'+name]=scores['consensus']+z[name]
        out['strong'+name]=q+2*z[name]
    drift=(~common)&far
    delay=common&far
    for name,signal in [('dis',drift*1.),('demote',delay*(-1.)),('soft',(1-both)*far),
        ('sep',np.abs(obs['s7']-obs['s3'])*far/3),('large',(obs['s3']==0)*far),
        ('local',tight.astype(float)),('near',obs['m25']-obs['m2']),
        ('small',((obs['s7']==0)&far)*1.),('risk',obs['m7']-obs['m25h'])]:
        for tag,k in [('neutral','neutral'),('plan','consensus')]:
            out[tag+name]=scores[k]+.2*signal
            out[tag+name+'2']=scores[k]+.4*signal
    return out

def evaluate(b,fn=rankers):
    b=prepare(b)
    scores=fn(b,b.v)
    out={}
    for name,s in scores.items():
        m=pick(b,s,b.pool,b.limit)
        out[name]=b.delta[m].sum(0)
    return out

def order(s,ref='neutral'):
    z={k:v-s[ref] for k,v in s.items()}
    def metric(k):
        d=z[k].mean(1)/np.array([4536,16728,2997])[:,None]
        return min(d.sum(1))+d.sum(1).mean()*.6+.3*d[:,4].mean()
    return z,sorted(z,key=metric,reverse=True)
if __name__=='__main__':
    s=compare(evaluate)
    z,k=order(s)
    show(z,k[:9]+['gain_inactive','agreement','consensus','net','signal','mixed','pos','neutraldis','neutraldemote'])
