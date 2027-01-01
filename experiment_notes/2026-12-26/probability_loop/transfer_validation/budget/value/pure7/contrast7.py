from signals7 import *
from evidence7 import opinion,combine

def rates(s):
    # Leave out each image's direct votes before estimating a geographic prior.
    D=s.D
    c=s.cc
    p=popularity(c)
    agree=(D[:,:6,:6]<=750).sum(2)>=4
    agree2=(D[:,:6,6]<=750)&s.spec[:,6,None]
    valid=s.ok[:,:6]&(c[:,:6]>0)
    eq=(c[:,:,None]==c[:,None,:6])&valid[:,None]
    def count(f):
        h=np.bincount(c[:,:6].ravel(),weights=(valid*f).ravel(),minlength=int(c.max())+1)
        return h[c]-(eq*f[:,None]).sum(2)
    total=count(valid)
    out={}
    for t,mask in [('coh',agree),('geo',agree2),('text',s.text[:,:6]),('disperse',~agree&~agree2)]:
        rel=(count(mask)-total*mask[valid].mean())/(total+30)
        out[t]=rel
    out['freq']=-p
    out['detail']=s.text*1.-.75
    out['raw']=np.column_stack([np.ones((len(s.i),6)),s.text[:,6:]])-1
    out['redundant']=-((D<=200).sum(2)-1).clip(0,5)/10
    return out

def stats(s,sl=1,dst=1):
    z=layers(s)
    m,h,coverage,prior,fine,weights,local,regional=z
    p,q,_=estimates(s,z,sl,dst)
    i,D,a=s.i,s.D,s.a
    repeated=(D[:,9:,9:]<=200).sum(2)>1
    duplicate=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    local_votes=weights.copy()
    wide_votes=weights.copy()
    local_votes[:,9:]*=1-.5*repeated
    wide_votes[:,9:]*=1-.5*duplicate
    medium=((local+regional)*local_votes[:,None]).sum(2)+2*p+q
    far=((local+2*regional)*wide_votes[:,None]).sum(2)+4*prior
    coarse=s.ok[:,7]&~s.spec[:,7]
    far+=2*coarse[:,None]/(1+(D[:,:,7]/3000)**2)
    def finish(v,u=medium):
        k=resolve(s,z,u,v,local=True)
        support=(D[:,:,:6]<=750).sum(2)
        protect=(support[i,a]>support[i,k])&~s.spec[i,k]
        return np.where(protect&(D[i,a,k]>200)&(D[i,a,k]<=2500),a,k)
    return finish,medium,far,(local+2*regional)*wide_votes[:,None],z

def compare(s):
    finish,m,f,mat,z=stats(s)
    out={'base':finish(f)}
    assert np.array_equal(out['base'],choose(s))
    for label,t in rates(s).items():
        for j in [1,-1]:
            out[label+str(j)]=finish(f+(mat*(np.exp(j*t)-1)[:,None]).sum(2))
    for tag,a in [('country',z[3]),('near',s.H),('precision',s.text),
                  ('self',s.H*(s.conf[:,0,None]>.7)),('prior',popularity(s.cc))]:
        for j in [2,-2]:
            out[tag+str(j)]=finish(f+j*a)
    return out
def screen(func=compare):
    data=[]
    for name in DEV:
        b=enrich(load7(name),name)
        s=visible(b);base=b.hit[b.i,choose(s)]
        data.append({k:(b.hit[b.i,v]-base).sum(0) for k,v in func(s).items()})
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})

if __name__=='__main__':screen()
