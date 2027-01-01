from dep_joint import *
from dep_repeat import filters

def guard(D,s,k,city,specific):
    x=D[:,8]
    d=D[np.arange(len(s)),s,8]
    repeat=(x[:,:6]<=25).any(1)
    geocoded=((x[:,6]<=25)&city)|((x[:,7]<=25)&specific)
    return np.where((d>2500)&repeat&~geocoded,s,k)

def outcomes(b):
    h=b.hit;i=b.i
    oldidx=revised(b)
    idx=oldidx.copy()
    for j in (0,1):
        v=np.full(len(i),j,bool)
        for t in (0,1):
            x=np.full(len(i),t,bool)
            m=j*2+t
            mask=visible(b.D,v,x)
            idx[m]=regional(mask,idx[m],b.city,v&b.specific)
            if t:
                idx[m]=guard(mask,idx[m-1],idx[m],b.city,v&b.specific)
    return h[i,idx],h[i,oldidx]

def family(D,a,city,specific,street,p):
    z,o=changes(D,a,city,specific,street,p)
    f=channels(D,a,city,specific,street,p)
    q=o['q']
    r={k:f[k] for k in ('gain_inactive','neutral','consensus','agreement','moves','pivot')}
    robust=q+2*z['credible']
    # Under a specific hierarchy observation or shared support, favor sharper routing.
    for key,m in [('v',specific),('common',o['common']),('near',o['ag']<=750),('city',city),
                  ('established',o['n']>=3),('unclear',o['n']<=1),('weak',o['s7']==0),
                  ('away',o['s3']==0),('support',(o['s7']>0)&specific)]:
        r[key+'conf']=np.where(m,f['consensus'],robust)
        r[key+'unc']=np.where(m,robust,f['consensus'])
    r['robust']=robust
    r['mix']=.5*(f['consensus']+robust)
    r['clipped']=np.minimum(robust,f['consensus'])
    r['open']=np.maximum(robust,f['consensus'])
    return r
def choice(b):
    h,_=outcomes(b)
    r=[family(*feat(b,np.full(len(b.i),u,bool))) for u in (0,1)]
    plans={k:np.column_stack([v[k] for v in r]) for k in r[0]}
    q=first(b.D[:,:7,:7],b.a,b.city,b.q)
    out={}
    for tag,v in [('old',b.q),('conflict',q['conflict0.5']),('echo',q['duplicate0.5']),('place',q['place1.0'])]:
        for k,r in plans.items():
            idx=decide(b,v,r)
            out[tag+k]=(h[idx,b.i]-b.med).sum(0)
    return out
if __name__=='__main__':
    s=compare(choice,('124','125','134','135','234','235'))
    z,k=order(s,'oldneutral')
    show(z,k[:10]+['oldconsensus','oldgain_inactive','oldagreement','oldrobust','conflictneutral','conflictconsensus'])
    for name in ['oldneutral','oldconsensus','oldgain_inactive','oldagreement']:
        print(name,s[name].mean(1).round(1))
