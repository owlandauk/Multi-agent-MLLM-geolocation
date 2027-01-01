"""Finite spatial belief on masked hypotheses. Propose a single spherical point."""
from joint43 import *

def modes(r,extra=False):
    # The midpoint covers both modes at 200km, including across the antimeridian.
    x=np.concatenate([r.x,r.lex,r.city],1)
    n=x.shape[1] if extra else 14
    d=geo(x,r.p[:,None])
    row,col=np.where((d[:,:n]>200)&(d[:,:n]<=400))
    new=toward(r.p[row],x[row,col],np.full(len(row),.5))
    after=geo(new[:,None],x[row])
    diff=np.stack([(after<=radius).astype(np.int8)-(d[row]<=radius) for radius in RADII],1)
    # Duplicate clusters within a family, including their alternative geocodes,
    # get sublinear support. Do not combine missing answers as negative evidence.
    fam=np.array(([0]*6+[1,2,-1]+[1]*5)*2+[2,2])
    ix=np.unique(row)
    weights=np.zeros_like(d)
    for chunk in range(0,len(ix),512):
        ii=ix[chunk:chunk+512]
        pairs=geo(x[ii,:,None],x[ii,None])
        repeat=((pairs<25)&(fam[:,None]==fam)).sum(2)
        weights[ii]=1/repeat.clip(1)
    return NS(row=row,col=col,delta=diff,weight=weights[row],new=new,d=d[row,col])

def pick(r,z,guard='isolated',power=.5,penalty=1.,prefer='coverage'):
    delta=(z.delta*z.weight[:,None,:]**power).sum(2)
    eligible=(delta[:,2]+penalty*delta[:,1]>1.e-6)&(delta[:,3:]>=-1.e-6).all(1)
    score=delta[:,2]+penalty*delta[:,1]+delta[:,3:].sum(1)
    if prefer=='far':score=z.d
    elif prefer=='near':score=500-z.d
    elif prefer=='margin':score*=np.maximum(400-z.d,1)/200
    score=np.where(eligible,score,-1)
    best=np.zeros(len(r.i))
    np.maximum.at(best,z.row,score)
    ok=(score>0)&(best[z.row]==score)&protect(r)[guard][z.row]
    chosen=np.full(len(r.i),len(z.row))
    np.minimum.at(chosen,z.row[ok],np.flatnonzero(ok))
    valid=chosen<len(z.row)
    pos=r.p.copy()
    pos[valid]=z.new[chosen[valid]]
    return pos

def scan(ds):
    r=original(ds);old=hits(ds,r.p)
    rows={}
    for extra in [False,True]:
        z=modes(r,extra)
        for power in [0,.5,1.]:
            for guard in ['low','isolated','none','outlier']:
                for pref in ['coverage','far','near','margin']:
                    key=(extra,power,guard,pref)
                    q=pick(r,z,guard,power,prefer=pref)
                    rows[key]=(hits(ds,q)-old).sum(0)
    return rows

if __name__=='__main__':
    data=[scan(ds) for ds in sets]
    allz={k:np.stack([r[k] for r in data]) for k in data[0]}
    for k,z in sorted(allz.items(),key=lambda x:x[1][:3,2].sum(),reverse=True):
        if z[:3].sum(1).min()>=-3 and z[:3,2].min()>0 and z[3,2]>=5:print(k,'net',z.sum(1),'200',z[:,2],'dis',z[3])
    print('max',max(z[3,2] for z in allz.values()))
